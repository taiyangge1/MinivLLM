"""Generated-text stopping and append-only text deltas (CPU only)."""


def sequence_text(seq, tokenizer):
    if seq.output_text is not None:
        return seq.output_text
    ids = seq.completion_token_ids
    if seq.finish_reason == "stop_token":
        ids = ids[:-1]
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def update_text(seq, tokenizer, reason=None):
    ids = seq.completion_token_ids
    if reason == "stop_token":
        ids = ids[:-1]
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    searchable = text.rstrip("\ufffd") if reason is None else text
    matches = [
        (searchable.find(stop), i, stop) for i, stop in enumerate(seq.stop) if stop in searchable
    ]
    if matches and reason not in {
        "eos",
        "stop_token",
        "cancelled",
        "timeout",
        "shutdown",
        "slow_consumer",
    }:
        at, _, stop = min(matches)
        text = text[: at + (len(stop) if seq.include_stop_str_in_output else 0)]
        reason, seq.stop_reason = "stop_string", stop
    seq.output_text = text
    if not seq.stream_text:
        seq.text_delta = ""
        return reason
    visible = text
    if reason is None:
        visible = visible.rstrip("\ufffd")  # Incomplete byte-level token tails.
        hold = max(
            (
                size
                for stop in seq.stop
                for size in range(1, min(len(stop), len(visible)) + 1)
                if visible.endswith(stop[:size])
            ),
            default=0,
        )
        if hold:
            visible = visible[:-hold]
    if not visible.startswith(seq.emitted_text):
        raise RuntimeError("Tokenizer revised already emitted text; cannot retract a text stream")
    seq.text_delta = visible[seq.text_emitted_chars :]
    seq.text_emitted_chars = len(visible)
    seq.emitted_text = visible
    return reason
