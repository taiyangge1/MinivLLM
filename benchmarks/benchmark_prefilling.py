import argparse
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

from myvllm.layers.attention import flash_attention_prefill as flash_attention
from myvllm.utils.experiment import experiment_report, save_report

# ============================================================================
# 1. PyTorch Standard (O(N²) memory)
# ============================================================================


def pytorch_standard_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Standard PyTorch attention - O(N²) memory"""
    output = torch.zeros_like(q)

    cu_seqlens_cpu = cu_seqlens.cpu().tolist()

    for i in range(len(cu_seqlens_cpu) - 1):
        start = cu_seqlens_cpu[i]
        end = cu_seqlens_cpu[i + 1]
        seq_len = end - start

        q_seq = q[start:end].transpose(0, 1)  # (num_heads, seq_len, head_dim)
        k_seq = k[start:end].transpose(0, 1)
        v_seq = v[start:end].transpose(0, 1)

        # GQA
        if num_kv_heads != num_heads:
            num_groups = num_heads // num_kv_heads
            k_seq = k_seq.repeat_interleave(num_groups, dim=0)
            v_seq = v_seq.repeat_interleave(num_groups, dim=0)

        # O(N²) attention matrix
        attn_scores = torch.matmul(q_seq, k_seq.transpose(1, 2)) * scale

        # Causal mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=q.device), diagonal=1).bool()
        attn_scores.masked_fill_(causal_mask.unsqueeze(0), float("-inf"))

        attn_probs = torch.softmax(attn_scores, dim=-1)
        out_seq = torch.matmul(attn_probs, v_seq).transpose(0, 1)

        output[start:end] = out_seq

    return output


# ============================================================================
# 2. Naive Triton (O(N²) memory, limited to short sequences)
# ============================================================================
@triton.jit
def naive_triton_attention_kernel(
    Q,
    K,
    V,
    Output,
    cu_seqlens_q_ptr,
    scale,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Naive Triton: materializes full O(N²) attention matrix.
    Memory limited: BLOCK_SIZE^2 * 4 bytes < ~48KB
    For BLOCK_SIZE=64: 64*64*4 = 16KB ✓
    For BLOCK_SIZE=128: 128*128*4 = 64KB ✗ (exceeds limit)
    """
    seq_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    kv_head_idx = head_idx // (num_heads // num_kv_heads)

    seq_start = tl.load(cu_seqlens_q_ptr + seq_idx)
    seq_end = tl.load(cu_seqlens_q_ptr + seq_idx + 1)
    seq_len = seq_end - seq_start

    if seq_len > BLOCK_SIZE:
        return  # Skip sequences that are too long

    # Load entire sequence
    offs_m = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, head_dim)
    mask = offs_m < seq_len

    q_ptrs = (
        Q
        + (seq_start + offs_m[:, None]) * num_heads * head_dim
        + head_idx * head_dim
        + offs_d[None, :]
    )
    k_ptrs = (
        K
        + (seq_start + offs_m[:, None]) * num_kv_heads * head_dim
        + kv_head_idx * head_dim
        + offs_d[None, :]
    )
    v_ptrs = (
        V
        + (seq_start + offs_m[:, None]) * num_kv_heads * head_dim
        + kv_head_idx * head_dim
        + offs_d[None, :]
    )

    q = tl.load(q_ptrs, mask=mask[:, None], other=0.0)
    k = tl.load(k_ptrs, mask=mask[:, None], other=0.0)
    v = tl.load(v_ptrs, mask=mask[:, None], other=0.0)

    # Compute full attention matrix - O(N²) memory!
    qk = tl.dot(q, tl.trans(k)) * scale  # (BLOCK_SIZE, BLOCK_SIZE)

    # Apply causal mask
    causal_mask = offs_m[:, None] >= offs_m[None, :]
    seq_mask = mask[:, None] & mask[None, :]
    qk = tl.where(causal_mask & seq_mask, qk, float("-inf"))

    # Softmax
    qk_max = tl.max(qk, axis=1)
    qk_exp = tl.exp(qk - qk_max[:, None])
    qk_sum = tl.sum(tl.where(seq_mask, qk_exp, 0.0), axis=1)
    attn = qk_exp / qk_sum[:, None]

    # Output
    out = tl.dot(attn.to(v.dtype), v)

    # Store
    o_ptrs = (
        Output
        + (seq_start + offs_m[:, None]) * num_heads * head_dim
        + head_idx * head_dim
        + offs_d[None, :]
    )
    tl.store(o_ptrs, out, mask=mask[:, None])


def naive_triton_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_seq_len: int,
) -> torch.Tensor:
    """Naive Triton - limited by shared memory for attention matrix"""
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    output = torch.empty_like(q)
    num_seqs = cu_seqlens.shape[0] - 1

    # Determine BLOCK_SIZE based on shared memory limits
    # Attention matrix uses BLOCK_SIZE^2 * 4 bytes
    # Target: < 48KB for safety
    # BLOCK_SIZE = 64 -> 16KB ✓
    # BLOCK_SIZE = 128 -> 64KB ✗

    if head_dim <= 64:
        BLOCK_SIZE = 128  # Risky but might work
    else:
        BLOCK_SIZE = 64  # Safe choice

    # Round up max_seq_len to power of 2, but cap at BLOCK_SIZE
    actual_size = 2 ** ((max_seq_len - 1).bit_length())
    actual_size = min(actual_size, BLOCK_SIZE)

    if max_seq_len > BLOCK_SIZE:
        print(
            f"      WARNING: seq_len ({max_seq_len}) > BLOCK_SIZE ({BLOCK_SIZE}), results may be incorrect"
        )

    grid = (num_seqs, num_heads)

    naive_triton_attention_kernel[grid](
        q,
        k,
        v,
        output,
        cu_seqlens,
        scale,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        BLOCK_SIZE=actual_size,
    )

    return output


# ============================================================================
# 3. Flash Attention (O(N) memory)
# ============================================================================
# Reuse the actual engine kernel; keep naive implementations as teaching baselines.


def find_crossover_point():
    """Reuse the correctness-checked benchmark rather than a second timing loop."""
    for length in [16, 32, 48, 64, 128, 256, 512, 1024]:
        result = benchmark(2, length, num_iter=20)
        if "Naive Triton" in result:
            ratio = result["Naive Triton"] / result["FlashAttention (engine)"]
            print(f"Naive / Flash latency: {ratio:.2f}x")


def analyze_kernel_launches():
    """A Triton grid counts program instances, not separate host kernel launches."""
    print("Each attention implementation launches one GPU kernel per call.")
    print("A larger Triton grid schedules more program instances inside that launch;")
    print("it does not multiply the CPU launch overhead by the grid size.")


def setup_data(num_seqs, seq_len, num_heads, num_kv_heads, head_dim):
    total_tokens = num_seqs * seq_len
    device = "cuda"

    q = torch.randn(total_tokens, num_heads, head_dim, device=device, dtype=torch.float16)
    k = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=torch.float16)
    v = torch.randn(total_tokens, num_kv_heads, head_dim, device=device, dtype=torch.float16)

    cu_seqlens = torch.tensor(
        [i * seq_len for i in range(num_seqs + 1)], device=device, dtype=torch.int32
    )

    scale = 1.0 / (head_dim**0.5)

    return q, k, v, cu_seqlens, scale


def benchmark(num_seqs, seq_len, num_heads=32, num_kv_heads=8, head_dim=128, num_iter=50):
    q, k, v, cu, scale = setup_data(num_seqs, seq_len, num_heads, num_kv_heads, head_dim)
    args = (q, k, v, cu, scale, num_heads, num_kv_heads, head_dim)
    reference = pytorch_standard_attention(q.float(), k.float(), v.float(), *args[3:])
    implementations = {
        "PyTorch": lambda: pytorch_standard_attention(*args),
        "FlashAttention (engine)": lambda: flash_attention(*args, max_seq_len=seq_len),
    }
    if seq_len <= (64 if head_dim > 64 else 128):
        implementations["Naive Triton"] = lambda: naive_triton_attention(*args, seq_len)
    print(f"\nPrefill: {num_seqs} sequences x {seq_len} tokens")
    results = {}
    for name, call in implementations.items():
        output = call()
        torch.testing.assert_close(output.float(), reference, atol=2e-2, rtol=2e-2)
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(num_iter):
            call()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / num_iter
        results[name] = elapsed
        print(f"{name}: {elapsed * 1000:.3f} ms (correctness passed)")
    return results


def main():
    parser = argparse.ArgumentParser(description="Prefill attention correctness and timing")
    parser.add_argument("--seq-lens", nargs="+", type=int, default=[60, 64, 1024, 4096])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/prefill.json"))
    args = parser.parse_args()
    if min([*args.seq_lens, args.batch_size, args.iters]) < 1:
        parser.error("lengths, batch and iters must be positive")
    torch.manual_seed(args.seed)
    print("Exact attention has quadratic compute; Flash uses linear auxiliary memory.")
    rows = [
        {"seq_len": n, "latency_seconds": benchmark(args.batch_size, n, num_iter=args.iters)}
        for n in args.seq_lens
    ]
    report = experiment_report(
        {"results": rows},
        workload={
            "seq_lens": args.seq_lens,
            "batch_size": args.batch_size,
            "num_heads": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
            "dtype": "float16",
            "seed": args.seed,
        },
        measurement={
            "warmup_calls": 5,
            "timed_calls": args.iters,
            "includes_initialization": False,
            "scope": "attention call including output allocation",
            "correctness": "float32 reference before timing",
        },
    )
    save_report(args.output, report)


if __name__ == "__main__":
    main()
