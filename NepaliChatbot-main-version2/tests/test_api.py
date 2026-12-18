from unittest.mock import patch

from fastapi.testclient import TestClient


def test_api_smoke(built_index):
    from backend.main import app
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200

        status = client.get("/api/documents/status").json()
        assert status["document_count"] == 8 and status["graph"]["nodes"] > 200

        r = client.post("/api/documents/retrieve", json={"query": "Where is Rara Lake?", "mode": "hypergraph", "k": 3})
        assert r.status_code == 200 and len(r.json()["results"]) == 3
        assert "रारा ताल" in r.json()["query_entities"]

        assert client.put("/api/documents/retrieval", json={"retrieval_mode": "chunk"}).json()["retrieval_mode"] == "chunk"
        assert client.put("/api/documents/retrieval", json={"retrieval_mode": "bogus"}).status_code == 422

        bad = client.post("/api/documents/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
        assert bad.status_code == 400

        # Chat with the LLM mocked out: retrieval + sources must flow through.
        with patch("backend.llm._chat", return_value="कोशी प्रदेश [१]"):
            r = client.post("/api/chat", json={"message": "सगरमाथा कुन जिल्लामा पर्छ?", "retrieval_mode": "hybrid"})
        body = r.json()
        assert r.status_code == 200, body
        assert body["rag_used"] and body["retrieval_mode"] == "hybrid" and len(body["sources"]) == 5
        sid = body["session_id"]
        assert client.get(f"/api/sessions/{sid}").json()["message_count"] >= 2
