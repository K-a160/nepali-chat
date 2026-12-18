"""Metrics for comparing retrieval modes on HyperNepaliQA.

Retrieval metrics use the gold *evidence sentences* of each question, not
chunk ids, so they stay valid if chunking settings change. A retrieved
passage "contains" an evidence sentence if the normalised sentence is a
substring of the normalised passage.

    evidence_recall@k   share of a question's evidence sentences found in the
                        top-k passages (partial credit for multi-hop)
    full_support@k      1 if *all* evidence sentences are in the top k — the
                        strict multi-hop metric: the LLM has everything it
                        needs to answer
    hit@k               1 if at least one evidence sentence is in the top k
    mrr                 1 / rank of the first passage with any evidence
    ndcg@k              graded by how many evidence sentences a passage holds
    answer_in_context   1 if the gold answer (or an alias) occurs in the
                        top-k passages; an LLM-free upper bound on accuracy

Answer metrics (only with --with-llm):

    accuracy            gold answer or alias occurs in the model's reply
    token_f1            word-overlap F1 between reply and gold answer
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from typing import Dict, List, Sequence

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_PUNCT = re.compile(r"[\s,।|.\-–—:;!?\"'()\[\]{}॥›]+")


def normalize_text(s: str) -> str:
    """For substring tests: NFC, ँ→ं, no zero-width chars, single spaces."""
    s = unicodedata.normalize("NFC", s or "")
    s = s.replace("\u200c", "").replace("\u200d", "").replace("\u0901", "\u0902")
    return re.sub(r"\s+", " ", s).strip().casefold()


def normalize_answer(s: str) -> str:
    """For answer matching: also unify digits and drop punctuation/commas,
    so '२,९१,६४,५७८' == '29164578' and 'वि.सं. १८२५' contains '1825'."""
    s = normalize_text(s).translate(_DEV_DIGITS)
    return _PUNCT.sub("", s)


def contains_answer(text: str, answers: Sequence[str]) -> bool:
    t = normalize_answer(text)
    return any(normalize_answer(a) and normalize_answer(a) in t for a in answers)


def evidence_hits(passages: List[str], evidence: List[str]) -> List[List[int]]:
    """hits[i] = indices of evidence sentences that passage i contains."""
    norm_ev = [normalize_text(e) for e in evidence]
    out = []
    for p in passages:
        np_ = normalize_text(p)
        out.append([j for j, e in enumerate(norm_ev) if e in np_])
    return out


def retrieval_scores(passages: List[str], evidence: List[str], answers: Sequence[str]) -> Dict[str, float]:
    hits = evidence_hits(passages, evidence)
    found = set(j for h in hits for j in h)
    n = len(evidence)

    first = next((i for i, h in enumerate(hits) if h), None)
    gains = [len(h) for h in hits]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted([1] * n + [0] * max(0, len(passages) - n), reverse=True)[: len(passages)]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))

    return {
        "evidence_recall": len(found) / n if n else 0.0,
        "full_support": 1.0 if n and len(found) == n else 0.0,
        "hit": 1.0 if found else 0.0,
        "mrr": 1.0 / (first + 1) if first is not None else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
        "answer_in_context": 1.0 if contains_answer(" ".join(passages), answers) else 0.0,
    }


def _tokens(s: str) -> List[str]:
    s = normalize_text(s).translate(_DEV_DIGITS)
    return [t for t in re.split(r"[\s,।|.\-–—:;!?\"'()\[\]{}]+", s) if t]


def token_f1(prediction: str, gold: str) -> float:
    p, g = _tokens(prediction), _tokens(gold)
    if not p or not g:
        return 0.0
    common = 0
    g_left = list(g)
    for t in p:
        if t in g_left:
            g_left.remove(t)
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 13) -> Dict[str, float]:
    """95% CI and one-sided p-value for mean(a) - mean(b) on the same questions."""
    assert len(a) == len(b)
    if not a:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    rng = random.Random(seed)
    idx = range(len(a))
    diffs = []
    for _ in range(n):
        sample = [rng.choice(idx) for _ in idx]
        diffs.append(mean([a[i] for i in sample]) - mean([b[i] for i in sample]))
    diffs.sort()
    observed = mean(a) - mean(b)
    worse = sum(1 for d in diffs if d <= 0)
    return {
        "diff": observed,
        "ci_low": diffs[int(0.025 * n)],
        "ci_high": diffs[int(0.975 * n) - 1],
        "p_value": worse / n,
    }
