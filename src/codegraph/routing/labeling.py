"""Generate router training labels from the pipeline itself, then train and pick a threshold.

For each question: build the evidence pack once, answer it with the local and the frontier tier,
verify both deterministically, and have a judge model score the local answer against the frontier
answer. Writes one JSON line per question. This costs real model calls: run it on a question set
you choose, and expect roughly (2 answers + 2 judge calls) x N requests.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from codegraph.answer.llm import LLM
from codegraph.answer.pipeline import SYSTEM_PROMPT, CodeGraphQA
from codegraph.answer.verify import verify
from codegraph.routing.router import LogisticRouter, RouteFeatures, choose_threshold, label_example, pareto

JUDGE_PROMPT = """You grade answers to questions about a code repository.
You are given a question, a REFERENCE answer and a CANDIDATE answer. Score how well the CANDIDATE
answers the question compared with the REFERENCE: correctness first, then completeness. Ignore style
and length. Reply with only an integer from 0 to 10."""


def make_judge(llm: LLM):
    def judge(question: str, candidate: str, reference: str) -> float:
        if candidate.strip() == reference.strip():
            return 1.0
        user = f"QUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\nCANDIDATE:\n{candidate}\n\nScore (0-10):"
        text = llm.complete(JUDGE_PROMPT, user, max_tokens=2000).text
        m = re.search(r"\b(10|\d)\b", text)
        return int(m.group(1)) / 10 if m else 0.0

    return judge


def generate_labels(
    qa: CodeGraphQA, questions: Iterable[str], local: LLM, frontier: LLM, judge: LLM, out: Path, delta: float = 0.1
) -> int:
    n = 0
    with out.open("a", encoding="utf-8") as fh:
        for question in questions:
            evidence, _ = qa.gather(question)
            user = "<evidence>\n" + "\n\n".join(e.render() for e in evidence) + f"\n</evidence>\n\nQuestion: {question}"

            def answer_with(tier: str) -> tuple[str, bool]:
                model = local if tier == "local" else frontier
                text = model.complete(SYSTEM_PROMPT, user).text
                return text, verify(text, evidence, qa.symbol_index).ok

            rec = label_example(question, evidence, answer_with, make_judge(judge), delta)
            fh.write(json.dumps(asdict(rec)) + "\n")
            n += 1
    return n


def train(labels_path: Path, out: Path, local_cost: float, frontier_cost: float, min_quality: float = 0.95,
          cv: int = 0) -> dict:
    """Fit the router and choose its threshold on predictions for data the weights did not see.

    cv=0: one split (every 4th example held out). cv=k: k-fold cross-validation; the threshold is chosen
    on the out-of-fold predictions for *every* example, which is far less noisy with few labels.
    The final weights are then refit on all examples.
    """
    rows = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 20:
        raise ValueError(f"need at least 20 labelled questions, got {len(rows)}")
    X = np.stack([RouteFeatures(**r["features"]).vector() for r in rows])
    y = np.array([1.0 if r["local_ok"] else 0.0 for r in rows])
    if cv >= 2:
        folds = np.arange(len(rows)) % cv
        p = np.zeros(len(rows))
        for k in range(cv):
            fold_router = LogisticRouter.fit(X[folds != k], y[folds != k])
            for i in np.where(folds == k)[0]:
                p[i] = fold_router.p_local_ok(RouteFeatures(**rows[i]["features"]))
        y_eval, test = y, np.ones(len(rows), bool)
        router = LogisticRouter.fit(X, y)
    else:
        # Hold out every 4th example to pick the threshold on data the weights did not see.
        test = np.arange(len(rows)) % 4 == 0
        router = LogisticRouter.fit(X[~test], y[~test])
        p = np.array([router.p_local_ok(RouteFeatures(**rows[i]["features"])) for i in np.where(test)[0]])
        y_eval = y[test]
    points = pareto(p, y_eval, local_cost, frontier_cost)
    best = choose_threshold(points, min_quality)
    router.threshold = best.threshold
    router.save(out)
    return {
        "examples": len(rows),
        "local_ok_rate": round(float(y.mean()), 3),
        "held_out": int(test.sum()),
        "evaluation": f"{cv}-fold cross-validation (out-of-fold predictions)" if cv >= 2 else "single 1-in-4 hold-out",
        "chosen": asdict(best),
        "weights": dict(zip(RouteFeatures.names(), np.round(router.w, 3).tolist())),
        "pareto": [asdict(pt) for pt in points],
    }
