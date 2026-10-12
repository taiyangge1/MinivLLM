import hashlib
import struct

import torch
import torch.nn as nn


def filter_logits(logits, temperature, top_k=None, top_p=None):
    """Temperature -> top-k -> nucleus, using Transformers' boundary semantics."""
    divisor = torch.where(temperature > 0, temperature, 1.0)
    scores = logits.float() / divisor.unsqueeze(-1)
    if top_k is not None:
        sorted_scores = scores.sort(dim=-1, descending=True).values
        indices = (top_k.clamp(1, scores.shape[-1]) - 1).unsqueeze(-1)
        threshold = sorted_scores.gather(1, indices)
        scores = scores.masked_fill((top_k[:, None] > 0) & (scores < threshold), -torch.inf)
    if top_p is not None:
        ordered, indices = scores.sort(dim=-1, descending=False)
        remove = ordered.softmax(dim=-1).cumsum(dim=-1) <= (1 - top_p[:, None])
        remove[:, -1] = False
        scores = scores.masked_fill(remove.scatter(1, indices, remove), -torch.inf)
    return scores


def request_noise(logits, sequences):
    """Draws depend only on (request seed, completion token index), not batch order."""
    if all(s.temperature == 0 for s in sequences):
        return None
    if all(s.seed is None and s.temperature > 0 for s in sequences):
        return None  # Retain the compiled random fast path for default batches.
    noise = torch.ones_like(logits, dtype=torch.float32)
    unseeded = [i for i, s in enumerate(sequences) if s.temperature > 0 and s.seed is None]
    if unseeded:
        values = torch.empty(
            (len(unseeded), logits.shape[-1]), device=logits.device, dtype=torch.float32
        ).exponential_(1)
        noise[unseeded] = values
    for i, seq in enumerate(sequences):
        if seq.temperature == 0 or seq.seed is None:
            continue
        digest = hashlib.blake2b(
            struct.pack("<QQ", seq.seed, seq.num_completion_tokens), digest_size=8
        ).digest()
        generator = torch.Generator(device=logits.device).manual_seed(
            int.from_bytes(digest, "little") & (2**63 - 1)
        )
        noise[i].exponential_(1, generator=generator)
    return noise


class SamplerLayer(nn.Module):
    """Greedy or exponential-race sampling, without mutating logits."""

    @torch.compile
    def forward(self, logits, temperature, *, top_k=None, top_p=None, noise=None, all_greedy=False):
        if all_greedy:
            return logits.argmax(dim=-1)
        probs = filter_logits(logits, temperature, top_k, top_p).softmax(dim=-1)
        if noise is None:
            noise = torch.empty_like(probs).exponential_(1)
        sampled = (probs / noise.clamp_min(1e-10)).argmax(dim=-1)
        return torch.where(temperature == 0, logits.argmax(dim=-1), sampled)
