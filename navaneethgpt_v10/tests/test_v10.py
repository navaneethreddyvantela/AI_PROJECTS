"""Offline v10 regressions; hosted generation and Qdrant retrieval mocked."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from backend.app import main, database, agentic_rag as rag, research, rag_service, ocr


def result(answer="The fee is INR 4,800. [S1]", status="verified_supported"):
    return {"answer": answer, "grounding_status": status, "sources": [], "retrieved_count": 2,
            "metrics": {"citation_corrections": 0}, "workflow": []}


class V10ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.patches = [
            patch.object(database, "DB_PATH", root / "test.db"),
            patch.object(main, "DATA_DIR", root),
            patch.object(main, "UPLOAD_DIR", root / "uploads"),
            patch.dict("os.environ", {"JWT_SECRET_KEY": "a-long-test-secret-for-NavaneethGPT-v10-tests"}),
            patch.object(rag_service, "process_pdf", return_value=(1, 2)),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.owner = self.login("owner")
        self.other = self.login("other")
        self.doc = self.upload(self.owner)
        self.other_doc = self.upload(self.other)

    def login(self, name):
        self.assertEqual(self.client.post("/api/v1/auth/register", json={"username": name, "password": "test-password-123"}).status_code, 201)
        response = self.client.post("/api/v1/auth/login", json={"username": name, "password": "test-password-123"})
        return {"Authorization": "Bearer " + response.json()["access_token"]}

    def upload(self, headers):
        pdf = PdfWriter()
        pdf.add_blank_page(width=612, height=792)
        buf = io.BytesIO()
        pdf.write(buf)
        response = self.client.post("/api/v1/documents/upload", headers=headers, files={"file": ("sample.pdf", buf.getvalue(), "application/pdf")})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def ask(self, **body):
        return self.client.post("/api/v1/documents/ask", headers=self.owner,
                                json={"question": "What is the course fee?", "document_ids": [self.doc], **body})

    def test_file_endpoint_ownership(self):
        url = f"/api/v1/documents/{self.doc}/file"
        self.assertEqual(self.client.get(url).status_code, 401)
        self.assertEqual(self.client.get(url, headers=self.other).status_code, 404)
        response = self.client.get(url, headers=self.owner)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b"%PDF-"))
        self.assertEqual(response.headers["cache-control"], "private, no-store")

    def test_scope_and_mode_validation(self):
        with patch.object(research, "research_answer") as run:
            self.assertEqual(self.ask(document_ids=[self.other_doc]).status_code, 404)
            self.assertEqual(self.ask(document_ids=[]).status_code, 400)
            self.assertEqual(self.ask(mode="compare").status_code, 400)
            run.assert_not_called()

    def test_memory_only_verified_same_scope_same_owner(self):
        with patch.object(research, "research_answer", return_value=result()):
            self.assertEqual(self.ask(conversation_id="chat1").status_code, 200)
        with patch.object(research, "research_answer", return_value=result()), patch.object(rag, "_groq_chat", return_value='{"question":"When is the robotics fee due?"}') as model:
            response = self.ask(conversation_id="chat1", question="When is it due?")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["resolved_question"], "When is the robotics fee due?")
        self.assertIn("prior_turns", model.call_args.args[1])
        with patch.object(research, "research_answer", return_value=result()), patch.object(rag, "_groq_chat") as model:
            # Same conversation identifier cannot read another user's memory.
            response = self.client.post("/api/v1/documents/ask", headers=self.other, json={"question":"How much?", "conversation_id":"chat1"})
            self.assertEqual(response.status_code, 200)
            model.assert_not_called()
        with patch.object(research, "research_answer", return_value=result()), patch.object(rag, "_groq_chat") as model:
            new_doc = self.upload(self.owner)
            self.assertEqual(self.ask(document_ids=[new_doc], conversation_id="chat1").status_code, 200)
            model.assert_not_called()

    def test_rejected_turn_not_used_for_memory(self):
        with patch.object(research, "research_answer", return_value=result(rag.UNVERIFIED_ANSWER, "rejected_unsupported_claims")):
            self.assertEqual(self.ask(conversation_id="failed").status_code, 200)
        with patch.object(research, "research_answer", return_value=result()), patch.object(rag, "_groq_chat") as model:
            self.assertEqual(self.ask(conversation_id="failed").status_code, 200)
            model.assert_not_called()

    def test_benchmark_is_not_sent_to_generation_and_evaluation_is_private(self):
        with patch.object(research, "research_answer", return_value=result()) as run:
            response = self.ask(expected_answer="INR 4800")
        self.assertTrue(response.json()["expected_match"])
        self.assertNotIn("INR 4800", str(run.call_args))
        own = self.client.get("/api/v1/documents/evaluation", headers=self.owner).json()
        other = self.client.get("/api/v1/documents/evaluation", headers=self.other).json()
        self.assertEqual(own["stats"]["benchmark_matches"], 1)
        self.assertEqual(other["stats"]["total"], 0)

    def test_verified_stream_and_rejected_stream(self):
        payload = {"question": "Fee?", "document_ids": [self.doc]}
        for status in ("verified_supported", "rejected_unsupported_claims"):
            answer = "Fee INR 4,800. [S1]" if status == "verified_supported" else rag.UNVERIFIED_ANSWER
            with patch.object(research, "research_answer", return_value=result(answer, status)):
                response = self.client.post("/api/v1/documents/ask/stream", headers=self.owner, json=payload)
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertEqual(events[0]["type"], "progress")
            self.assertEqual(events[-1]["type"], "result")
            delta = "".join(e["text"] for e in events if e["type"] == "answer_delta")
            self.assertEqual(delta, answer if status == "verified_supported" else "")


class ResearchTests(unittest.TestCase):
    def test_comparison_balances_and_verifies(self):
        def retrieve(uid, question, variants, ids):
            return ([{"document_id": ids[0], "file_name": ids[0]+".pdf", "page_number": 1,
                      "text": "The fee is INR 4800.", "chunk_index": 0}], {"dense_hits": 2})
        with patch.object(rag, "GROQ_API_KEY", "mock"), patch.object(rag, "_rewrite_queries", return_value=(["fee"], "")), \
             patch.object(rag, "_hybrid_retrieve", side_effect=retrieve) as retrieve_mock, \
             patch.object(rag, "_rerank", side_effect=lambda q, rows, k:(rows, "FlashRank")), \
             patch.object(rag, "_generate_answer", side_effect=lambda q,rows:("Fees are INR 4800. [S1] [S2]", rag._build_context(rows)[1])), \
             patch.object(rag, "_validate_with_retry", return_value=("Fees are INR 4800. [S1] [S2]", "verified_supported", [], 0)) as verify:
            ret = research.research_answer(1, "Compare fees", ["a","b"], "compare")
        self.assertEqual(ret["covered_document_ids"], ["a","b"])
        self.assertEqual(retrieve_mock.call_count, 2)
        verify.assert_called_once()
        self.assertEqual(ret["grounding_status"], "verified_supported")

    def test_summary_page_spread_and_rejection(self):
        rows = [{"document_id": "a", "file_name":"a.pdf", "page_number": i+1, "chunk_index":i, "text":f"page {i+1}"} for i in range(20)]
        with patch.object(rag, "GROQ_API_KEY", "mock"), patch.object(rag, "_scroll_user_chunks", return_value=rows), \
             patch.object(rag, "_generate_answer", side_effect=lambda q,rows:("bad draft [S1]",rag._build_context(rows)[1])), \
             patch.object(rag, "_validate_with_retry", return_value=(rag.UNVERIFIED_ANSWER,"rejected_unsupported_claims",[],2)):
            ret = research.research_answer(1,"Summarize",["a"],"summary",6)
        self.assertEqual(ret["sources"][0]["page_number"],1)
        self.assertEqual(ret["sources"][-1]["page_number"],20)
        self.assertEqual(ret["retrieved_count"],6)
        self.assertEqual(ret["answer"],rag.UNVERIFIED_ANSWER)

    def test_benchmark_rejected_answer_never_matches(self):
        self.assertFalse(research.expected_match("fee",result("fee","rejected_invalid_citations")))

    def test_scanned_page_ingestion_preserves_page_number(self):
        pdf = PdfWriter()
        pdf.add_blank_page(width=612,height=792)
        buf = io.BytesIO()
        pdf.write(buf)
        with patch.object(ocr,"OCR_ENABLED",True), patch.object(ocr,"extract_page",return_value="The scanned kit deposit is INR 1,000."):
            pages,chunks = rag_service.extract_pdf_chunks(buf.getvalue())
        self.assertEqual(pages,1)
        self.assertEqual(chunks[0]["page_number"],1)
        self.assertIn("1,000",chunks[0]["text"])


if __name__ == "__main__":
    unittest.main()
