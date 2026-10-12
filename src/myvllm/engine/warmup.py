"""CPU-only planning of representative activation-memory profiling shapes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WarmupCase:
    name: str
    queries: tuple[int, ...]
    contexts: tuple[int, ...]
    lengths: tuple[int, ...]
    is_prefill: bool

    @property
    def logit_rows(self):
        return sum(end == length for end, length in zip(self.contexts, self.lengths))


def plan_warmup(config):
    budget = config["max_num_batched_tokens"]
    maximum = config["max_model_length"]
    sequences = config["max_num_sequences"]
    rows = min(budget, sequences)

    def split(total, limit, count):
        result = []
        while total and len(result) < count:
            amount = min(total, limit)
            result.append(amount)
            total -= amount
        return tuple(result)

    total = min(budget, sequences * maximum)
    longest = split(total, maximum, sequences)
    quotient, remainder = divmod(total, rows)
    balanced = tuple(quotient + (i < remainder) for i in range(rows))
    cases = [
        WarmupCase("prefill_tokens", longest, longest, longest, True),
        WarmupCase("prefill_requests", balanced, balanced, balanced, True),
        WarmupCase("decode", (1,) * rows, (maximum,) * rows, (maximum,) * rows, False),
    ]
    if config["enable_chunked_prefill"] and maximum > 1:
        partial = split(min(budget, sequences * (maximum - 1)), maximum - 1, sequences)
        cases.append(
            WarmupCase(
                "partial_prefill",
                partial,
                (maximum - 1,) * len(partial),
                (maximum,) * len(partial),
                True,
            )
        )
        if rows > 1:
            queries = (1,) * (rows - 1) + (min(budget - rows + 1, maximum - 1),)
            cases.append(
                WarmupCase(
                    "mixed_requests",
                    queries,
                    (maximum,) * (rows - 1) + (maximum - 1,),
                    (maximum,) * rows,
                    True,
                )
            )
            queries = (1,) + split(budget - 1, maximum - 1, sequences - 1)
            cases.append(
                WarmupCase(
                    "mixed_tokens",
                    queries,
                    (maximum,) + (maximum - 1,) * (len(queries) - 1),
                    (maximum,) * len(queries),
                    True,
                )
            )
    unique, seen = [], set()
    for case in cases:
        shape = (case.queries, case.contexts, case.lengths, case.is_prefill)
        if shape not in seen:
            unique.append(case)
            seen.add(shape)
    return unique
