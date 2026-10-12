"""GPU checks; set MINIVLLM_TEST_MODEL to enable local-checkpoint integration."""

import gc
import os
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PagedChunkAttentionTests(unittest.TestCase):
    def test_paged_chunks_against_dense_causal_reference(self):
        from myvllm.layers.attention import paged_attention_prefill, store_kvcache

        torch.manual_seed(7)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for block_size, head_dim in ((3, 16), (16, 64), (4, 128)):
                with self.subTest(dtype=dtype, block_size=block_size, head_dim=head_dim):
                    # Include a decode row, an offset chunk, and multiple query tiles.
                    prefixes, counts = [17, 0, 65], [1, 5, 35]
                    heads, kv_heads = 4, 2
                    ends = [a + b for a, b in zip(prefixes, counts)]
                    needed = [(end + block_size - 1) // block_size for end in ends]
                    physical = torch.randperm(sum(needed)).tolist()
                    tables, offset = [], 0
                    for count in needed:
                        tables.append(physical[offset : offset + count])
                        offset += count
                    cache_shape = (sum(needed), block_size, kv_heads, head_dim)
                    k_cache = torch.empty(cache_shape, device="cuda", dtype=dtype)
                    v_cache = torch.empty_like(k_cache)
                    qs, references, boundaries = [], [], [0]
                    for prefix, count, end, table in zip(prefixes, counts, ends, tables):
                        q = torch.randn(count, heads, head_dim, device="cuda", dtype=dtype)
                        k = torch.randn(end, kv_heads, head_dim, device="cuda", dtype=dtype)
                        v = torch.randn_like(k)
                        slots = torch.tensor(
                            [
                                table[i // block_size] * block_size + i % block_size
                                for i in range(end)
                            ],
                            device="cuda",
                        )
                        store_kvcache(k, v, k_cache, v_cache, slots, block_size)
                        expanded_k = k.float().repeat_interleave(heads // kv_heads, dim=1)
                        expanded_v = v.float().repeat_interleave(heads // kv_heads, dim=1)
                        scores = torch.einsum("qhd,khd->hqk", q.float(), expanded_k) / head_dim**0.5
                        allowed = torch.arange(end, device="cuda")[None, :] <= (
                            prefix + torch.arange(count, device="cuda")[:, None]
                        )
                        probs = scores.masked_fill(~allowed[None, :, :], -torch.inf).softmax(-1)
                        references.append(torch.einsum("hqk,khd->qhd", probs, expanded_v))
                        qs.append(q)
                        boundaries.append(boundaries[-1] + count)
                    width = max(needed)
                    table_tensor = torch.tensor(
                        [t + [-1] * (width - len(t)) for t in tables],
                        device="cuda",
                        dtype=torch.int32,
                    )
                    actual = paged_attention_prefill(
                        torch.cat(qs),
                        k_cache,
                        v_cache,
                        torch.tensor(boundaries, device="cuda", dtype=torch.int32),
                        torch.tensor(ends, device="cuda", dtype=torch.int32),
                        table_tensor,
                        head_dim**-0.5,
                        heads,
                        kv_heads,
                        head_dim,
                        block_size,
                        max(counts),
                    )
                    tolerance = 0.015 if dtype == torch.bfloat16 else 0.002
                    torch.testing.assert_close(
                        actual.float(), torch.cat(references), atol=tolerance, rtol=tolerance
                    )


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_TEST_MODEL"),
    "CUDA and MINIVLLM_TEST_MODEL required",
)
class LocalModelChunkTests(unittest.TestCase):
    def test_sampling_heavy_batch_fits_profiled_activation_reservation(self):
        from myvllm import LLM, SamplingParams

        with LLM(
            {
                "model_name_or_path": os.environ["MINIVLLM_TEST_MODEL"],
                "max_model_length": 64,
                "max_num_batched_tokens": 64,
                "max_num_sequences": 16,
                "block_size": 4,
                "max_cached_blocks": 64,
                "enable_chunked_prefill": True,
                "enforce_eager": True,
            }
        ) as engine:
            report = engine.model_runner.memory_profile
            self.assertEqual(max(case["logit_rows"] for case in report["warmup_cases"]), 16)
            self.assertTrue(any(case["logit_rows"] == 0 for case in report["warmup_cases"]))
            current = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            result = engine.generate(
                [[100, 101, 102, 103]] * 16, SamplingParams(max_tokens=4, ignore_eos=True)
            )
            torch.cuda.synchronize()
            transient = torch.cuda.max_memory_allocated() - current
            print(
                f"sampling-heavy runtime={transient} reserved={report['activation_reserve_bytes']}"
            )
            self.assertEqual(sum(map(len, result["token_ids"])), 64)
            self.assertLessEqual(transient, report["activation_reserve_bytes"] + 2**20)
            self.assertLessEqual(torch.cuda.max_memory_allocated(), report["budget_bytes"])
            self.assertTrue(
                any(case["name"].endswith("_filtered_sampling") for case in report["warmup_cases"])
            )
            current = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            result = engine.generate(
                [[100, 101, 102, 103]] * 16,
                SamplingParams(max_tokens=4, ignore_eos=True, top_k=40, top_p=0.9, seed=42),
            )
            torch.cuda.synchronize()
            transient = torch.cuda.max_memory_allocated() - current
            self.assertEqual(sum(map(len, result["token_ids"])), 64)
            self.assertLessEqual(transient, report["activation_reserve_bytes"] + 2**20)
            self.assertLessEqual(torch.cuda.max_memory_allocated(), report["budget_bytes"])
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    def test_bfloat16_full_vs_chunked(self):
        self._check_modes("bfloat16")

    def test_float16_full_vs_chunked(self):
        self._check_modes("float16")

    def _check_modes(self, dtype):
        from myvllm import LLM, SamplingParams

        prompts = [[100 + i for i in range(length)] for length in (11, 23, 39)]
        params = SamplingParams(max_tokens=8, ignore_eos=True)
        baseline = None
        baseline_logits = None
        for chunked, eager in ((False, True), (True, True), (True, False)):
            events, captured = [], {i: [] for i in range(len(prompts))}
            with LLM(
                {
                    "model_name_or_path": os.environ["MINIVLLM_TEST_MODEL"],
                    "max_model_length": 64,
                    "max_num_batched_tokens": 5 if chunked else 64,
                    "max_num_sequences": 3,
                    "block_size": 4,
                    "max_cached_blocks": 12,
                    "dtype": dtype,
                    "enable_chunked_prefill": chunked,
                    "enforce_eager": eager,
                },
                trace_callback=events.append,
            ) as engine:
                # Argmax is test-only, removing sampling randomness from comparison.
                runner = engine.model_runner
                if not eager:
                    memory = runner.memory_profile
                    print(
                        f"graph runtime={memory['measured_graph_bytes']} "
                        f"reserved={memory['graph_reserve_bytes']}"
                    )
                    self.assertLessEqual(
                        memory["measured_graph_bytes"], memory["graph_reserve_bytes"] + 2**21
                    )
                runner.sampler = lambda logits, temperature: logits.argmax(dim=-1)
                original_run = runner.run_model
                projected_rows = []
                head_hook = runner.model.lm_head.register_forward_hook(
                    lambda module, inputs, output: projected_rows.append(output.shape[0])
                )
                ids = [engine.add_prompt(prompt, params) for prompt in prompts]
                by_id = {sid: i for i, sid in enumerate(ids)}

                def capture(input_ids, is_prefill):
                    logits = original_run(input_ids, is_prefill)
                    scheduled = next(e for e in reversed(events) if e["event"] == "scheduled")
                    row = 0
                    for index, seq in enumerate(scheduled["sequences"]):
                        if (
                            seq["num_cached_tokens"] + seq["num_scheduled_tokens"]
                            == seq["num_tokens"]
                        ):
                            captured[by_id[seq["seq_id"]]].append(logits[row].float().cpu())
                            row += 1
                    if row:
                        self.assertEqual(logits.shape[0], row)
                    else:
                        self.assertIsNone(logits)
                    return logits

                runner.run_model = capture
                outputs = {}
                for _ in range(300):
                    if engine.scheduler.is_finished():
                        break
                    finished, count, _ = engine.step()
                    self.assertLessEqual(count, 5 if chunked else 64)
                    outputs.update(finished)
                self.assertTrue(engine.scheduler.is_finished())
                head_hook.remove()
                self.assertEqual(sum(projected_rows), len(prompts) * params.max_tokens)
                result = [outputs[sid] for sid in ids]
                self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 12)
                if chunked:
                    self.assertTrue(any(e["event"] == "prefill_chunk" for e in events))
                    self.assertTrue(any(e.get("phase") == "mixed" for e in events))
                    self.assertTrue(any(e["event"] == "preempt" for e in events))
                if baseline is None:
                    baseline, baseline_logits = result, captured
                else:
                    self.assertEqual(result, baseline)
                    for index in captured:
                        self.assertEqual(len(captured[index]), 8)
                        actual = torch.stack(captured[index])
                        reference = torch.stack(baseline_logits[index])
                        error = actual - reference
                        rmse = error.square().mean().sqrt().item()
                        relative_l2 = (error.norm() / reference.norm()).item()
                        print(
                            f"chunked={chunked} eager={eager} prompt={index}: "
                            f"max_logit_error={error.abs().max().item():.6f} "
                            f"rmse={rmse:.6f} relative_l2={relative_l2:.6f}"
                        )
                        # Rounding changes with query/batch shape and recompute
                        # versus decode. Logit scale varies with each prompt, so
                        # bound relative L2 and outliers rather than absolute
                        # RMSE or elementwise relative error near zero. FP16
                        # has three more mantissa bits, allowing tighter bounds.
                        # Identical argmax tokens are required independently.
                        if dtype == "bfloat16":
                            self.assertLess(relative_l2, 0.025)
                            self.assertLess(error.abs().max().item(), 1.0)
                        else:
                            self.assertLess(relative_l2, 0.004)
                            self.assertLess(error.abs().max().item(), 0.125)
            # This test creates six engines in one process. Clear compiler
            # caches/graph references between modes so previous model instances
            # do not affect the next engine's GPU-memory profiling.
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
