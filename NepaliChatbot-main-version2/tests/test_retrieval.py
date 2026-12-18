from backend.services import hybrid_retrieval, rag_service
from evaluation.metrics import normalize_text


def _has(results, phrase):
    return any(normalize_text(phrase) in normalize_text(r["text"]) for r in results)


def test_index_and_graph_are_built(built_index):
    graph = hybrid_retrieval.load_graph()
    assert built_index["result"]["chunks"] == rag_service.vector_count() > 50
    assert len(graph.hyperedges) > 50 and len(graph.nodes) > 200
    assert graph.edge_vectors is not None and len(graph.edge_vectors) == len(graph.hyperedges)


def test_every_mode_respects_k(built_index):
    for mode in hybrid_retrieval.MODES + hybrid_retrieval.ABLATION_MODES:
        for k in (1, 3, 5):
            assert len(hybrid_retrieval.retrieve("नेपालको राजधानी कुन हो?", mode=mode, k=k)) == k


def test_multi_hop_expansion_reaches_bridge_passage(built_index):
    q = "Which province contains the district where Mount Everest is located?"
    res = hybrid_retrieval.retrieve(q, mode="hypergraph", k=5)
    assert _has(res, "सोलुखुम्बु जिल्लामा पर्छ")
    koshi = [r for r in res if "कोशी प्रदेश" in r["text"] and "सोलुखुम्बु" in r["text"]]
    assert koshi and koshi[0].get("expanded") and "सोलुखुम्बु" in koshi[0]["via"]


def test_hub_entities_are_ignored(built_index):
    graph = hybrid_retrieval.load_graph()
    assert graph.is_hub("नेपाल")
    assert not graph.is_hub("सोलुखुम्बु")


def test_delete_removes_passages(built_index, tmp_path):
    from backend.config import settings
    path = tmp_path / "zz_test.md"
    path.write_text("# परीक्षण\n\nझिल्मिल ताल डोटी जिल्लामा पर्छ।\n", encoding="utf-8")
    before = rag_service.vector_count()
    rag_service.ingest_file(str(path), "zz_test.md")
    assert rag_service.vector_count() == before + 1
    assert _has(hybrid_retrieval.retrieve("झिल्मिल ताल", mode="chunk", k=1), "झिल्मिल ताल")
    assert rag_service.delete_document_from_index("zz_test.md")
    assert rag_service.vector_count() == before
    assert not _has(hybrid_retrieval.retrieve("झिल्मिल ताल", mode="hybrid", k=5), "झिल्मिल ताल")
