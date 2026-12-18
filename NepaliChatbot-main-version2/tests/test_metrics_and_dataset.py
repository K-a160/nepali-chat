import json

from evaluation.metrics import contains_answer, paired_bootstrap, retrieval_scores, token_f1


def test_answer_normalisation():
    assert contains_answer("जनसंख्या 29164578 छ", ["२,९१,६४,५७८"])
    assert contains_answer("वि.सं. १८२५ मा", ["1825"])
    assert contains_answer("काठमाडौँ", ["काठमाडौं"])
    assert not contains_answer("पोखरा", ["काठमाडौं"])


def test_retrieval_scores():
    s = retrieval_scores(["क ख ग", "घ ङ", "च छ"], ["घ ङ", "च छ"], ["छ"])
    assert s["evidence_recall"] == 1.0 and s["full_support"] == 1.0
    assert s["mrr"] == 0.5 and s["answer_in_context"] == 1.0
    s = retrieval_scores(["क ख ग"], ["घ ङ", "च छ"], ["छ"])
    assert s["hit"] == 0.0 and s["full_support"] == 0.0


def test_token_f1_and_bootstrap():
    assert token_f1("कोशी प्रदेश हो", "कोशी प्रदेश") == 0.8
    r = paired_bootstrap([1, 1, 1, 0], [0, 0, 1, 0])
    assert r["diff"] == 0.5 and r["ci_low"] <= r["diff"] <= r["ci_high"]


def test_dataset_is_valid(built_index):
    from backend.services import rag_service
    from evaluation.run_comparison import validate
    with open("evaluation/datasets/nepali_qa.json", encoding="utf-8") as f:
        ds = json.load(f)
    qs = ds["questions"]
    assert 50 <= len(qs) <= 100
    assert sum(q["type"] == "multi" for q in qs) >= 20
    assert validate(qs, rag_service._load_metadata()) == []
