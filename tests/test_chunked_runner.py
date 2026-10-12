import unittest

import torch

from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.sequence import Sequence
from myvllm.utils.context import get_context, reset_context


class ChunkedRunnerTests(unittest.TestCase):
    def tearDown(self):
        reset_context()

    def test_mixed_input_positions_slots_and_sampling(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = 4
        runner.config = {"enable_chunked_prefill": True}
        runner.rank = 0
        runner._tensor = lambda values, dtype=torch.long: torch.tensor(values, dtype=dtype)
        partial = Sequence(list(range(10)), 4)
        partial.num_cached_tokens, partial.num_scheduled_tokens = 5, 3
        partial.block_table = [4, 1]
        decode = Sequence([10, 11, 12, 13], 4)
        decode.append_token(14)
        decode.num_cached_tokens, decode.num_scheduled_tokens = 4, 1
        decode.block_table = [2, 7]
        ids = runner.prepare_prefill([partial, decode])
        context = get_context()
        self.assertEqual(ids.tolist(), [5, 6, 7, 14])
        self.assertEqual(context.positions.tolist(), [5, 6, 7, 4])
        self.assertEqual(context.slot_mapping.tolist(), [5, 6, 7, 28])
        self.assertEqual(context.context_lens.tolist(), [8, 5])
        self.assertEqual(context.cu_seqlens_q.tolist(), [0, 3, 4])
        self.assertEqual(context.cu_seqlens_k.tolist(), [0, 8, 13])
        self.assertEqual(context.max_seqlen_q, 3)
        calls = []

        def run_model(ids, prefill):
            self.assertEqual(get_context().logit_indices.tolist(), [3])
            return torch.tensor([[3.0, 4.0]])

        runner.run_model = run_model

        def sample(logits, temperatures):
            calls.append(logits.tolist())
            return logits.argmax(dim=-1)

        runner.sampler = sample
        self.assertEqual(runner.run([partial, decode], True), [None, 1])
        self.assertEqual(calls, [[[3.0, 4.0]]])
        self.assertIsNone(get_context().positions)
        # Clamp Python-sized integers before constructing a fixed-width tensor.
        decode.top_k = 2**100

        def filtered_sample(logits, temperatures, *, top_k):
            self.assertEqual(top_k.tolist(), [2])
            return logits.argmax(dim=-1)

        runner.sampler = filtered_sample
        self.assertEqual(runner.run([partial, decode], True), [None, 1])

    def test_intermediate_chunk_executes_backbone_without_head_or_sampler(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = 4
        runner.config = {"enable_chunked_prefill": True}
        runner.rank = 0
        runner.enforce_eager = True
        runner._tensor = lambda values, dtype=torch.long: torch.tensor(values, dtype=dtype)
        forwarded = []

        class Model:
            def __call__(self, ids):
                forwarded.append(ids.tolist())
                return ids.float().unsqueeze(-1)

            def compute_logits(self, hidden):
                raise AssertionError("Intermediate chunks must skip LM Head")

        runner.model = Model()
        runner.sampler = lambda *_: self.fail("Intermediate chunks must not sample")
        seq = Sequence(list(range(10)), 4)
        seq.block_table = [0]
        seq.num_scheduled_tokens = 3
        self.assertEqual(runner.run([seq], True), [None])
        self.assertEqual(forwarded, [[0, 1, 2]])

    def test_prefix_suffix_uses_paged_attention_without_chunking(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = 4
        runner.config = {"enable_chunked_prefill": False, "enable_prefix_caching": True}
        runner._tensor = lambda values, dtype=torch.long: torch.tensor(values, dtype=dtype)
        seq = Sequence(list(range(10)), 4)
        seq.num_cached_tokens, seq.num_scheduled_tokens = 8, 2
        seq.block_table = [3, 7, 1]
        ids = runner.prepare_prefill([seq])
        self.assertEqual(ids.tolist(), [8, 9])
        self.assertEqual(get_context().positions.tolist(), [8, 9])
        self.assertEqual(get_context().slot_mapping.tolist(), [4, 5])
        self.assertEqual(get_context().context_lens.tolist(), [10])

    def test_head_projects_only_selected_hidden_rows(self):
        from myvllm.layers.embedding_head import ParallelLMHead
        from myvllm.utils.context import set_context

        head = ParallelLMHead(7, 3)
        with torch.no_grad():
            head.weight.copy_(torch.arange(21).reshape(7, 3))
        hidden = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        set_context(True, cu_seqlens_q=torch.tensor([0, 2, 6]))
        get_context().logit_indices = torch.tensor([5])
        actual = head(hidden)
        self.assertEqual(actual.shape, (1, 7))
        torch.testing.assert_close(actual, torch.nn.functional.linear(hidden[[5]], head.weight))


if __name__ == "__main__":
    unittest.main()
