"""Pinned official VQA and MMF TextVQA scorers, with Python 3 print adaptation.

Upstream snapshots and licenses are retained verbatim under official/. VQA's
normalization guard and answer identity semantics deliberately remain intact.
"""

import contextlib
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent / "official"


@lru_cache(maxsize=1)
def implementations():
    metadata = json.loads((BASE / "sources.json").read_text())
    classes = {}
    for name, entry in metadata.items():
        path = BASE / (name + ".txt")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Official scorer snapshot changed")
        source = path.read_text()
        if name == "vqa":
            source = source.replace(
                'print "computing accuracy"', 'print("computing accuracy")'
            ).replace('print "Done computing accuracy"', 'print("Done computing accuracy")')
        namespace = {"__name__": "minivllm_official_" + name}
        exec(compile(source, str(path), "exec"), namespace)
        classes[name] = namespace
    return classes


def official_score(task, prediction, references, *, question_type="unknown", answer_type="unknown"):
    if task not in {"vqa", "ocr"} or len(references) != 10:
        raise ValueError("Official VQA/TextVQA scoring requires ten human answers")
    modules = implementations()
    if task == "ocr":
        evaluator = modules["textvqa"]["TextVQAAccuracyEvaluator"]()
        return evaluator.eval_pred_list([dict(pred_answer=prediction, gt_answers=references)])
    # answer_id is important: upstream excludes the current annotator by dict
    # identity/equality, not every other annotator who wrote the same answer.
    gt = SimpleNamespace(
        qa={
            0: dict(
                answers=[dict(answer=a, answer_id=i + 1) for i, a in enumerate(references)],
                question_type=question_type,
                answer_type=answer_type,
            )
        },
        getQuesIds=lambda: [0],
    )
    pred = SimpleNamespace(qa={0: dict(answer=prediction)})
    evaluator = modules["vqa"]["VQAEval"](gt, pred, n=10)
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator.evaluate()
    return evaluator.accuracy["overall"] / 100


def scorer_identity():
    implementations()
    return json.loads((BASE / "sources.json").read_text())
