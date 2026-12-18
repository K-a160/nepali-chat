# HyperNepaliRAG vs conventional RAG — evaluation results

*Generated 2026-12-18T08:14:40 by `evaluation/run_comparison.py`.*

## Setup

| Item | Value |
|---|---|
| Corpus | 8 documents, 85 passages |
| Hypergraph | 312 entities, 85 hyperedges, 5.85 entities per hyperedge on average |
| Embeddings | tfidf: char 2-4-gram TF-IDF (hashed) |
| Entity extraction | gazetteer |
| Expansion | up to 2 of k passages, 1 hop(s) |
| Questions | 96 (59 single-hop, 25 multi-hop Nepali, 12 English) |

Every mode returns the same number of passages k, so the comparison is fair.

## Table 1 — Retrieval quality, all questions

| Mode | Recall@1 | Recall@3 | Recall@5 | Full support@1 | Full support@3 | Full support@5 | MRR@5 | nDCG@5 | Answer in context@5 |
|---|---|---|---|---|---|---|---|---|---|
| Chunk RAG (baseline) | 0.727 | 0.800 | 0.819 | 0.604 | 0.729 | 0.760 | 0.865 | 0.818 | 0.792 |
| HyperNepaliRAG | 0.759 | 0.882 | 0.924 | 0.635 | 0.802 | 0.875 | 0.922 | 0.889 | 0.885 |
| Hybrid (RRF) | 0.727 | 0.868 | 0.887 | 0.604 | 0.792 | 0.823 | 0.891 | 0.854 | 0.844 |
| Hypergraph − expansion | 0.759 | 0.852 | 0.898 | 0.635 | 0.760 | 0.823 | 0.922 | 0.875 | 0.833 |
| Hypergraph − entity seeds | 0.727 | 0.819 | 0.845 | 0.604 | 0.750 | 0.802 | 0.867 | 0.831 | 0.833 |

## Table 2 — By question type (k = 5)

| Mode | all — full support | single-hop (ne) — full support | multi-hop (ne) — full support | English questions — full support | all — answer in context | single-hop (ne) — answer in context | multi-hop (ne) — answer in context | English questions — answer in context |
|---|---|---|---|---|---|---|---|---|
| Chunk RAG (baseline) | 0.760 | 1.000 | 0.560 | 0.000 | 0.792 | 1.000 | 0.600 | 0.167 |
| HyperNepaliRAG | 0.875 | 1.000 | 0.680 | 0.667 | 0.885 | 1.000 | 0.720 | 0.667 |
| Hybrid (RRF) | 0.823 | 1.000 | 0.600 | 0.417 | 0.844 | 1.000 | 0.640 | 0.500 |
| Hypergraph − expansion | 0.823 | 1.000 | 0.520 | 0.583 | 0.833 | 1.000 | 0.560 | 0.583 |
| Hypergraph − entity seeds | 0.802 | 1.000 | 0.680 | 0.083 | 0.833 | 1.000 | 0.760 | 0.167 |

(n = all: 96, single-hop (ne): 59, multi-hop (ne): 25, English questions: 12)

## Table 3 — Difference from the chunk baseline (k = 5, paired bootstrap, 2000 resamples)

| Mode | Metric [questions] | Δ vs chunk | 95% CI | p (Δ ≤ 0) |
|---|---|---|---|---|
| HyperNepaliRAG | full_support [all] | +0.115 | [+0.042, +0.198] | 0.002 |
| HyperNepaliRAG | full_support [multi-hop (ne)] | +0.120 | [-0.120, +0.360] | 0.201 |
| HyperNepaliRAG | answer_in_context [all] | +0.094 | [+0.021, +0.167] | 0.007 |
| HyperNepaliRAG | answer_in_context [multi-hop (ne)] | +0.120 | [-0.120, +0.360] | 0.201 |
| HyperNepaliRAG | evidence_recall [all] | +0.104 | [+0.047, +0.167] | 0.000 |
| HyperNepaliRAG | evidence_recall [multi-hop (ne)] | +0.060 | [-0.060, +0.180] | 0.200 |
| Hybrid (RRF) | full_support [all] | +0.062 | [+0.000, +0.125] | 0.033 |
| Hybrid (RRF) | full_support [multi-hop (ne)] | +0.040 | [-0.120, +0.200] | 0.410 |
| Hybrid (RRF) | answer_in_context [all] | +0.052 | [-0.010, +0.115] | 0.056 |
| Hybrid (RRF) | answer_in_context [multi-hop (ne)] | +0.040 | [-0.120, +0.200] | 0.410 |
| Hybrid (RRF) | evidence_recall [all] | +0.068 | [+0.021, +0.120] | 0.003 |
| Hybrid (RRF) | evidence_recall [multi-hop (ne)] | +0.020 | [-0.060, +0.100] | 0.409 |
| Hypergraph − expansion | full_support [all] | +0.062 | [+0.010, +0.125] | 0.019 |
| Hypergraph − expansion | full_support [multi-hop (ne)] | -0.040 | [-0.120, +0.000] | 1.000 |
| Hypergraph − expansion | answer_in_context [all] | +0.042 | [+0.000, +0.094] | 0.063 |
| Hypergraph − expansion | answer_in_context [multi-hop (ne)] | -0.040 | [-0.120, +0.000] | 1.000 |
| Hypergraph − expansion | evidence_recall [all] | +0.078 | [+0.026, +0.135] | 0.000 |
| Hypergraph − expansion | evidence_recall [multi-hop (ne)] | -0.020 | [-0.060, +0.000] | 1.000 |
| Hypergraph − entity seeds | full_support [all] | +0.042 | [-0.021, +0.104] | 0.116 |
| Hypergraph − entity seeds | full_support [multi-hop (ne)] | +0.120 | [-0.120, +0.360] | 0.192 |
| Hypergraph − entity seeds | answer_in_context [all] | +0.042 | [-0.010, +0.104] | 0.090 |
| Hypergraph − entity seeds | answer_in_context [multi-hop (ne)] | +0.160 | [-0.080, +0.360] | 0.097 |
| Hypergraph − entity seeds | evidence_recall [all] | +0.026 | [-0.010, +0.062] | 0.090 |
| Hypergraph − entity seeds | evidence_recall [multi-hop (ne)] | +0.060 | [-0.060, +0.180] | 0.190 |

## Table 4 — Retrieval latency (ms per question, k = 5)

| Mode | mean | p50 | p95 |
|---|---|---|---|
| Chunk RAG (baseline) | 1.0 | 0.6 | 0.8 |
| HyperNepaliRAG | 1.2 | 0.5 | 3.4 |
| Hybrid (RRF) | 2.0 | 1.2 | 5.2 |
| Hypergraph − expansion | 0.6 | 0.3 | 1.7 |
| Hypergraph − entity seeds | 0.7 | 0.4 | 2.4 |

## Examples

Multi-hop questions where HyperNepaliRAG found all evidence and chunk RAG did not: **8**. Questions where chunk RAG did better: **3**.

- **m01** विश्वको सबैभन्दा अग्लो हिमाल पर्ने जिल्ला कुन प्रदेशमा पर्छ? → *कोशी प्रदेश* (reached through: गोरखा, ताप्लेजुङ, म्याग्दी, संखुवासभा, सोलुखुम्बु)
- **m09** एकसिङ्गे गैंडाका लागि प्रसिद्ध राष्ट्रिय निकुञ्ज पर्ने जिल्ला कुन प्रदेशमा पर्छ? → *बागमती प्रदेश* (reached through: चितवन, चितवन राष्ट्रिय निकुञ्ज, रसुवा, सगरमाथा राष्ट्रिय निकुञ्ज)
- **m10** बाह्रसिङ्गा मृगका लागि प्रसिद्ध निकुञ्ज पर्ने प्रदेशको राजधानी कुन हो? → *गोदावरी* (reached through: कञ्चनपुर, चितवन, रसुवा, सुदूरपश्चिम प्रदेश)
- **m14** नेपालको दोस्रो ठूलो ताल भएको सहर कुन प्रदेशको राजधानी हो? → *गण्डकी प्रदेश* (reached through: कास्की, पोखरा, मनाङ, मुगु)
- **m17** छठ पर्व निकै प्रसिद्ध भएको सहर कुन जिल्लामा पर्छ? → *धनुषा* (reached through: कञ्चनपुर, जनकपुर, मधेश प्रदेश, सुदूरपश्चिम प्रदेश)

Chunk RAG did better on: m07, m12, m19

## How to read this

- **Recall@k**: share of the gold evidence sentences that appear in the top k passages.
- **Full support@k**: the question gets 1 only if *every* evidence sentence was retrieved. For multi-hop questions this is the key metric: the LLM cannot answer without both facts.
- **Answer in context**: the gold answer string appears somewhere in the retrieved passages. It does not need an LLM, so it isolates retrieval quality.
- **Δ vs chunk** with a 95% CI that excludes 0 means the difference is unlikely to be chance on this question set.
- These numbers use the offline TF-IDF embeddings. Re-run with `--backend ollama --model bge-m3 --with-llm` for the final thesis numbers.
