"""Local inference and CPU-only scheduling walkthrough: uv run python main.py --help."""

import argparse
import json
from pathlib import Path

from myvllm import SamplingParams


class TraceWriter:
    def __init__(self, stream, seq_id=None):
        self.stream = stream
        self.seq_id = seq_id

    def __call__(self, record):
        # Always retain the full record on disk; only filter the console view.
        self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.stream.flush()
        sequences = record["sequences"]
        if self.seq_id is not None:
            sequences = [seq for seq in sequences if seq["seq_id"] == self.seq_id]
            if not sequences:
                return
        phase = record.get("phase", "")
        print(
            f"[step={record['step']} {record['event']} {phase}] "
            f"waiting={record['waiting']} running={record['running']} "
            f"KV空闲/占用={record['free_blocks']}/{record['used_blocks']}"
        )
        for seq in sequences:
            print(
                f"  请求 {seq['seq_id']}: {seq['status']} "
                f"tokens={seq['num_tokens']} generated={seq['num_completion_tokens']} "
                f"cached={seq['num_cached_tokens']} blocks={seq['block_table']} "
                f"scheduled={seq['num_scheduled_tokens']} "
                f"last_token={seq['last_token']}"
            )


def scheduler_demo(
    trace, chunked=False, budget=2, prefix=False, policy="fifo", chunk_limit=None, aging=8
):
    """Fake sampled IDs, real scheduler; tiny cache deliberately causes preemption."""
    from myvllm.engine.scheduler import Scheduler
    from myvllm.engine.sequence import Sequence

    scheduler = Scheduler(
        2,
        budget if chunked else 16,
        3,
        2,
        None,
        trace_callback=trace,
        enable_chunked_prefill=chunked,
        enable_prefix_caching=prefix,
        prefill_scheduler=policy,
        max_prefill_chunk_tokens=chunk_limit,
        prefill_aging_steps=aging,
    )
    for ids in ([10, 11, 12], [20, 21]):
        scheduler.add_sequence(Sequence(ids, 2, SamplingParams(max_tokens=4)))
    while not scheduler.is_finished():
        seqs, _ = scheduler.schedule()
        scheduler.postprocess(
            seqs,
            [
                100 + scheduler.step_id
                if seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq)
                else None
                for seq in seqs
            ],
        )


def main():
    parser = argparse.ArgumentParser(description="MiniVLLM 本地推理与请求状态追踪")
    parser.add_argument("--model", help="本地模型目录（包含 config.json 与 safetensors 权重）")
    parser.add_argument("--prompt", action="append", help="可重复指定，构造多个请求")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0, help="0 为 greedy")
    parser.add_argument("--seed", type=int, help="请求级随机 seed")
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--stop", action="append", help="可重复指定停止字符串")
    parser.add_argument("--stop-token-id", action="append", type=int)
    parser.add_argument("--include-stop-str", action="store_true")
    parser.add_argument("--max-model-length", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prefix-cache", action="store_true", help="启用完整 KV 块前缀复用")
    parser.add_argument("--repeat", type=int, default=1, help="同一引擎重复生成，观察前缀命中")
    parser.add_argument(
        "--chunked-prefill", action="store_true", help="启用分块预填充和 decode 优先"
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, help="单步 token 预算；分块模式默认 16"
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--prefill-scheduler", choices=["fifo", "fair"], default="fifo")
    parser.add_argument("--prefill-chunk", type=int, help="每个请求每步的 prefill token 上限")
    parser.add_argument("--aging-steps", type=int, default=8, help="prefill 等待老化阈值（调度步）")
    parser.add_argument("--trace-file", type=Path, default=Path("traces/requests.jsonl"))
    parser.add_argument("--trace-seq", type=int, help="终端仅显示该请求；文件仍保留全部事件")
    parser.add_argument("--scheduler-demo", action="store_true", help="无 GPU 演示调度，不执行模型")
    args = parser.parse_args()
    try:
        sampling = SamplingParams(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            top_k=args.top_k,
            top_p=args.top_p,
            stop=args.stop,
            stop_token_ids=args.stop_token_id,
            include_stop_str_in_output=args.include_stop_str,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not args.chunked_prefill and (
        args.prefill_scheduler != "fifo" or args.prefill_chunk is not None
    ):
        parser.error("prefill-scheduler= fair 和 prefill-chunk 需要 chunked-prefill")
    if args.aging_steps < 1 or (args.prefill_chunk is not None and args.prefill_chunk < 1):
        parser.error("aging-steps 和 prefill-chunk 必须为正整数")
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if not args.scheduler_demo:
        if not args.model:
            parser.error("推理需要 --model 本地模型目录；无 GPU 可用 --scheduler-demo")
        config_path = Path(args.model).expanduser().resolve() / "config.json"
        if not config_path.is_file():
            parser.error(f"未找到 {config_path}")
        metadata = json.loads(config_path.read_text())
        model_type = metadata.get("model_type")
        if model_type not in {"qwen3", "llama"}:
            parser.error(f"当前框架不支持 model_type={model_type}；支持 qwen3、llama")
        args.model = str(config_path.parent)
        print(f"模型目录: {args.model}，架构: {model_type}")

    args.trace_file.parent.mkdir(parents=True, exist_ok=True)
    # A new run replaces the file; use --trace-file to retain separate runs.
    with args.trace_file.open("w", encoding="utf-8") as stream:
        trace = TraceWriter(stream, args.trace_seq)
        if args.scheduler_demo:
            print("CPU 调度演示：token 为模拟值，不是模型输出。")
            scheduler_demo(
                trace,
                args.chunked_prefill,
                args.max_num_batched_tokens if args.max_num_batched_tokens is not None else 2,
                args.prefix_cache,
                args.prefill_scheduler,
                args.prefill_chunk,
                args.aging_steps,
            )
        else:
            from myvllm import LLM

            with LLM(
                {
                    "model_name_or_path": args.model,
                    "max_model_length": args.max_model_length,
                    "max_num_batched_tokens": (
                        args.max_num_batched_tokens
                        if args.max_num_batched_tokens is not None
                        else (16 if args.chunked_prefill else args.max_model_length)
                    ),
                    "enable_chunked_prefill": args.chunked_prefill,
                    "enable_prefix_caching": args.prefix_cache,
                    "prefill_scheduler": args.prefill_scheduler,
                    "max_prefill_chunk_tokens": args.prefill_chunk,
                    "prefill_aging_steps": args.aging_steps,
                    "block_size": args.block_size,
                    "gpu_memory_utilization": args.gpu_memory_utilization,
                    "enforce_eager": True,
                },
                trace_callback=trace,
            ) as engine:
                prompts = args.prompt or ["请用一句话解释什么是 KV Cache。"]
                inputs = [
                    engine.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=True,
                        add_generation_prompt=True,
                        **({"enable_thinking": False} if model_type == "qwen3" else {}),
                    )
                    for prompt in prompts
                ]
                for iteration in range(args.repeat):
                    output = engine.generate(inputs, sampling)
                    for prompt, answer in zip(prompts, output["text"]):
                        print(f"\n第 {iteration + 1} 轮，问题: {prompt}\n回答: {answer}")
                    if args.prefix_cache:
                        print(f"Prefix cache: {engine.prefix_cache_stats()}")
    print(f"\n完整事件记录: {args.trace_file.resolve()}")


if __name__ == "__main__":
    main()
