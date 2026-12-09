import gc
import os
import unittest

import torch

from myvllm import LLM, SamplingParams


@unittest.skipUnless(
    torch.cuda.is_available() and os.environ.get("MINIVLLM_TEST_MODEL"),
    "CUDA and MINIVLLM_TEST_MODEL required",
)
class KiviEngineTests(unittest.TestCase):
    def test_short_and_split_graph_dispatch_crosses_context_threshold(self):
        model = os.environ["MINIVLLM_TEST_MODEL"]

        class CountReplay:
            def __init__(self, graph, counts, kind):
                self.graph, self.counts, self.kind = graph, counts, kind

            def replay(self):
                self.counts[self.kind] += 1
                self.graph.replay()

        for bits in (2, 4):
            expected = None
            for eager in (True, False):
                config = dict(
                    model_name_or_path=model,
                    dtype="float16",
                    block_size=32,
                    kv_cache_quantization="kivi",
                    kv_cache_bits=bits,
                    kv_cache_group_size=32,
                    kv_cache_residual_tokens=128,
                    max_model_length=1024,
                    max_num_sequences=2,
                    max_num_batched_tokens=128,
                    max_prefill_chunk_tokens=128,
                    max_cached_blocks=80,
                    enable_chunked_prefill=True,
                    enable_prefix_caching=False,
                    enforce_eager=eager,
                )
                counts = dict(short=0, long=0)
                with LLM(config) as engine:
                    if not eager:
                        self.assertEqual(engine.model_runner.short_context_limit, 256)
                        for kind, graphs in (
                            ("short", engine.model_runner.short_graphs),
                            ("long", engine.model_runner.graphs),
                        ):
                            self.assertEqual(set(graphs), {1, 2})
                            for size in list(graphs):
                                graphs[size] = CountReplay(graphs[size], counts, kind)
                    outputs = [
                        engine.generate(
                            [list(range(100, 100 + length))],
                            SamplingParams(temperature=0, max_tokens=16, ignore_eos=True),
                        )["token_ids"]
                        for length in (128, 250, 512)
                    ]
                    if eager:
                        expected = outputs
                    else:
                        self.assertEqual(outputs, expected)
                        self.assertGreater(counts["short"], 0)
                        self.assertGreater(counts["long"], 0)
                    self.assertFalse(
                        any(b.ref_count for b in engine.scheduler.block_manager.blocks)
                    )
                del engine
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()

    def test_graph_prefix_preemption_cancellation_and_reuse(self):
        model = os.environ["MINIVLLM_TEST_MODEL"]
        for bits in (4, 2):
            config = dict(
                model_name_or_path=model,
                dtype="float16",
                block_size=32,
                kv_cache_quantization="kivi",
                kv_cache_bits=bits,
                kv_cache_group_size=32,
                kv_cache_residual_tokens=32,
                max_model_length=128,
                max_num_sequences=3,
                max_num_batched_tokens=32,
                max_prefill_chunk_tokens=16,
                max_cached_blocks=12,
                enable_chunked_prefill=True,
                enable_prefix_caching=True,
            )
            params = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
            prompt = list(range(100, 165))
            reference = None
            for eager in (True, False):
                with self.subTest(bits=bits, eager=eager):
                    events = []
                    with LLM(
                        config | dict(enforce_eager=eager), trace_callback=events.append
                    ) as engine:
                        cold = engine.generate([prompt], params)["token_ids"]
                        if reference is None:
                            reference = cold
                        else:
                            self.assertEqual(reference, cold)
                        cache = engine.model_runner.kivi_cache
                        self.assertGreater(cache.compressed_pages, 0)
                        for block in engine.scheduler.block_manager.blocks:
                            if block.cache_key is not None:
                                self.assertIn(block.block_id, cache.quantized)
                                self.assertEqual(cache.planner.mapping[block.block_id], -1)
                        events.clear()
                        engine.generate([prompt + [200], prompt + [201]], params)
                        self.assertGreater(engine.prefix_cache_stats()["hit_tokens"], 0)
                        self.assertFalse(
                            any(b.ref_count for b in engine.scheduler.block_manager.blocks)
                        )
                        # Cancel a partial request, then force physical IDs to be reused.
                        engine.clear_prefix_cache()
                        request = engine.add_prompt(
                            prompt, SamplingParams(temperature=0, max_tokens=40, ignore_eos=True)
                        )
                        engine.step()
                        self.assertTrue(engine.cancel_request(request))
                        self.assertFalse(
                            any(b.ref_count for b in engine.scheduler.block_manager.blocks)
                        )
                        engine.generate([list(range(300, 365))], params)
                    del engine
                    torch._dynamo.reset()
                    gc.collect()
                    torch.cuda.empty_cache()
            # A tight pool forces recomputation after a decode needs another page.
            events = []
            with LLM(
                config
                | dict(enforce_eager=False, enable_prefix_caching=False, max_cached_blocks=6),
                trace_callback=events.append,
            ) as engine:
                engine.generate(
                    [list(range(100, 139)), list(range(200, 239)), list(range(300, 339))],
                    SamplingParams(temperature=0, max_tokens=28, ignore_eos=True),
                )
                self.assertTrue(any(e["event"] == "preempt" for e in events))
                self.assertFalse(any(b.ref_count for b in engine.scheduler.block_manager.blocks))
            del engine
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

    def test_full_prefill_original_kv_and_compact_prefix_suffix(self):
        config = dict(
            model_name_or_path=os.environ["MINIVLLM_TEST_MODEL"],
            dtype="float16",
            block_size=32,
            max_model_length=128,
            max_num_sequences=2,
            max_num_batched_tokens=128,
            max_cached_blocks=8,
            kv_cache_group_size=32,
            kv_cache_residual_tokens=32,
            enable_prefix_caching=True,
            enforce_eager=False,
        )
        prompt = list(range(100, 165))
        first = None
        for bits in (None, 4, 2):
            with LLM(
                config
                | dict(kv_cache_quantization="kivi" if bits else None, kv_cache_bits=bits or 4)
            ) as engine:
                params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
                cold = engine.generate([prompt], params)["token_ids"]
                if first is None:
                    first = cold[0][0]
                self.assertEqual(first, cold[0][0])
                engine.generate([prompt], params)
                self.assertGreater(engine.prefix_cache_stats()["hit_tokens"], 0)
                self.assertFalse(any(b.ref_count for b in engine.scheduler.block_manager.blocks))
                if bits:
                    self.assertEqual(engine.model_runner.kivi_cache.staging_pages, 4)
                    self.assertGreater(engine.model_runner.kivi_cache.compressed_pages, 0)
            del engine
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
