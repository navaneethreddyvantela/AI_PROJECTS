"""Offline regression tests: no Groq API, PDF ingestion, database or FlashRank model access."""
import json
import unittest
from unittest.mock import patch

from backend.app import agentic_rag as rag


QUESTION = "What is the SparkStart Robotics course fee?"
FEE = "The SparkStart Robotics course fee is INR 4,800."
WRONG = FEE + " [S2]"
RIGHT = FEE + " [S1]"
FILE = "NavaneethGPT_RAG_Test_Document.pdf"
CHUNKS = [
    {
        "document_id": "test", "file_name": FILE, "page_number": 3,
        "text": "Course Course fee What is included SparkStart Robotics INR 4,800 Six sessions, shared robotics kit, printed activity booklet. Data Detectives INR 3,200.",
        "rerank_score": 0.997121, "retrieval_methods": ["bm25", "dense"],
    },
    {
        "document_id": "test", "file_name": FILE, "page_number": 4,
        "text": "2 February 2026 SparkStart cohort A begins First robotics session; 16:00 in Studio 204.",
        "rerank_score": 0.964575, "retrieval_methods": ["bm25", "dense"],
    },
]


def verdict(supported, issues=(), correction=""):
    return json.dumps({
        "supported": supported, "unsupported_claims": list(issues),
        "corrected_answer": correction,
    })


REJECT = verdict(False, ["Citation [S2] does not support INR 4,800; [S1] contains the fee."], RIGHT)
APPROVE = verdict(True)


def structured(text=FEE, ids=("S1",)):
    return json.dumps({"claims": [{"text": text, "source_ids": list(ids)}]})


STRUCTURED_RIGHT = structured()
STRUCTURED_WRONG = structured(ids=("S2",))


class CitationRetryTests(unittest.TestCase):
    def setUp(self):
        self.context, self.sources = rag._build_context(CHUNKS)

    def assert_map(self, prompt):
        self.assertEqual(json.loads(prompt.split("EVIDENCE MAP (JSON):\n", 1)[1]), json.loads(self.context))

    def test_live_failure_empty_draft_first_repair_empty_second_succeeds(self):
        with patch.object(rag, "_groq_chat", side_effect=["", STRUCTURED_RIGHT, APPROVE]) as chat:
            result = rag._validate_with_retry(QUESTION, "", self.sources)
        self.assertEqual(result, (RIGHT, "verified_supported", [], 2))
        self.assertEqual(chat.call_count, 3)
        self.assertIn('"correction_attempt": 2', chat.call_args_list[1].args[1])
        self.assertTrue(all(call.kwargs["json_mode"] for call in chat.call_args_list))

    def test_actual_page_four_also_supports_fee(self):
        chunks = [CHUNKS[0], {**CHUNKS[1], "text": "What is the SparkStart fee? INR 4,800."}]
        with patch.object(rag, "_groq_chat", side_effect=[STRUCTURED_WRONG, APPROVE]) as chat:
            draft, sources = rag._generate_answer(QUESTION, chunks)
            result = rag._validate_with_retry(QUESTION, draft, sources)
        self.assertEqual(result, (WRONG, "verified_supported", [], 0))
        self.assertIn("Either source is valid", chat.call_args_list[1].args[0])

    def test_renderer_uses_only_explicit_allowed_ids(self):
        self.assertEqual(rag._render_structured_answer(STRUCTURED_RIGHT, self.sources), RIGHT)
        self.assertEqual(rag._render_structured_answer(STRUCTURED_WRONG, self.sources), WRONG)
        for bad in ("", structured(ids=()), structured(ids=("S99",)), structured(ids=("S1", "S9")), structured(text=RIGHT)):
            with self.subTest(bad=bad):
                self.assertEqual(rag._render_structured_answer(bad, self.sources), "")

    def test_exact_s2_to_s1_mismatch_corrected_and_reverified(self):
        with patch.object(rag, "_groq_chat", side_effect=[REJECT, APPROVE]) as chat:
            answer, status, issues, corrections = rag._validate_with_retry(QUESTION, WRONG, self.sources)
        self.assertEqual((answer, status, issues, corrections), (RIGHT, "verified_supported", [], 1))
        self.assertEqual(chat.call_count, 2)
        first, second = [call.args[1] for call in chat.call_args_list]
        self.assertIn(WRONG, first)
        self.assertIn(RIGHT, second)
        self.assert_map(first)
        self.assert_map(second)

    def test_correct_initial_answer_needs_no_correction(self):
        with patch.object(rag, "_groq_chat", return_value=APPROVE) as chat:
            result = rag._validate_with_retry(QUESTION, RIGHT, self.sources)
        self.assertEqual(result, (RIGHT, "verified_supported", [], 0))
        self.assertEqual(chat.call_count, 1)

    def test_second_correction_can_succeed(self):
        middle = "SparkStart costs INR 4,900. [S1]"
        with patch.object(rag, "_groq_chat", side_effect=[
            verdict(False, ["Wrong marker."], middle),
            verdict(False, ["Wrong amount."], RIGHT), APPROVE,
        ]) as chat:
            result = rag._validate_with_retry(QUESTION, WRONG, self.sources)
        self.assertEqual(result, (RIGHT, "verified_supported", [], 2))
        self.assertEqual(chat.call_count, 3)

    def test_two_corrections_exhausted_rejects_even_valid_markers(self):
        with patch.object(rag, "_groq_chat", side_effect=[
            verdict(False, ["Wrong citation."], "Fee INR 9,999. [S1]"),
            verdict(False, ["Wrong number."], "Fee INR 8,888. [S1]"),
            verdict(False, ["Wrong number."], RIGHT),
        ]) as chat:
            answer, status, _, corrections = rag._validate_with_retry(QUESTION, WRONG, self.sources)
        self.assertEqual(answer, rag.UNVERIFIED_ANSWER)
        self.assertEqual(status, "rejected_unsupported_claims")
        self.assertEqual(corrections, 2)
        self.assertEqual(chat.call_count, 3)

    def test_missing_unknown_and_malformed_markers_are_repaired_then_verified(self):
        for draft in (FEE, FEE+" [S99]", FEE+" [s1]", FEE+" [S1, S2]", FEE+" [S1] [S9]", FEE+" [S1] [S0]"):
            with self.subTest(draft=draft):
                with patch.object(rag, "_groq_chat", side_effect=[STRUCTURED_RIGHT, APPROVE]) as chat:
                    result = rag._validate_with_retry(QUESTION, draft, self.sources)
                self.assertEqual(result, (RIGHT, "verified_supported", [], 1))
                self.assertEqual(chat.call_count, 2)
                self.assertIn("REPAIR INPUT", chat.call_args_list[0].args[1])
                self.assertIn("DRAFT ANSWER", chat.call_args_list[1].args[1])
                for call in chat.call_args_list:
                    self.assert_map(call.args[1])

    def test_repair_returns_unknown_marker_then_is_fixed_and_verified(self):
        with patch.object(rag, "_groq_chat", side_effect=[structured(ids=("S9",)), STRUCTURED_RIGHT, APPROVE]) as chat:
            result = rag._validate_with_retry(QUESTION, FEE, self.sources)
        self.assertEqual(result, (RIGHT, "verified_supported", [], 2))
        self.assertEqual(chat.call_count, 3)

    def test_verifier_suggestion_on_success_is_not_accepted_unchecked(self):
        changed = "SparkStart costs INR 999,999. [S1]"
        changed_again = "SparkStart costs INR 888,888. [S1]"
        with patch.object(rag, "_groq_chat", side_effect=[
            verdict(True, correction=changed),
            verdict(False, ["False price."], changed_again),
            verdict(False, ["False price."], RIGHT),
        ]) as chat:
            result = rag._validate_with_retry(QUESTION, RIGHT, self.sources)
        self.assertEqual(result[0], rag.UNVERIFIED_ANSWER)
        self.assertEqual(result[1], "rejected_unsupported_claims")
        self.assertEqual(result[3], 2)
        self.assertEqual(chat.call_count, 3)
        self.assertIn(changed, chat.call_args_list[1].args[1])
        self.assertIn(changed_again, chat.call_args_list[2].args[1])

    def test_invalid_citations_after_all_repairs_never_reach_verifier(self):
        with patch.object(rag, "_groq_chat", side_effect=[structured(ids=("S9",)), structured(ids=("S10",))]) as chat:
            answer, status, _, corrections = rag._validate_with_retry(QUESTION, FEE, self.sources)
        self.assertEqual((answer, status, corrections), (rag.UNVERIFIED_ANSWER, "rejected_invalid_citations", 2))
        self.assertEqual(chat.call_count, 2)
        self.assertTrue(all("REPAIR INPUT" in call.args[1] for call in chat.call_args_list))

    def test_failed_repair_call_withholds_initial_draft(self):
        with patch.object(rag, "_groq_chat", side_effect=RuntimeError("offline")):
            answer, status, _, corrections = rag._validate_with_retry(QUESTION, FEE, self.sources)
        self.assertEqual((answer, status, corrections), (rag.UNVERIFIED_ANSWER, "rejected_verifier_unavailable", 1))

    def test_changed_answer_is_independently_verified(self):
        with patch.object(rag, "_groq_chat", side_effect=[verdict(True, correction=RIGHT), APPROVE]) as chat:
            result = rag._validate_with_retry(QUESTION, WRONG, self.sources)
        self.assertEqual(result, (RIGHT, "verified_supported", [], 1))
        self.assertEqual(chat.call_count, 2)

    def test_unavailable_or_malformed_verifier_fails_closed(self):
        for response in ("not json", '{"supported": true}', '{"supported": true, "unsupported_claims": "none", "corrected_answer": ""}', RuntimeError("offline")):
            with self.subTest(response=response):
                with patch.object(rag, "_groq_chat", side_effect=[response]) as chat:
                    answer, status, _, corrections = rag._validate_with_retry(QUESTION, RIGHT, self.sources)
                self.assertEqual((answer, status, corrections), (rag.UNVERIFIED_ANSWER, "rejected_verifier_unavailable", 0))
                self.assertEqual(chat.call_count, 1)

    def test_no_progress_stops_without_accepting_draft(self):
        with patch.object(rag, "_groq_chat", side_effect=[
            verdict(False, ["Wrong citation."], WRONG), STRUCTURED_WRONG, STRUCTURED_WRONG,
        ]) as chat:
            answer, status, _, corrections = rag._validate_with_retry(QUESTION, WRONG, self.sources)
        self.assertEqual((answer, status, corrections), (rag.UNVERIFIED_ANSWER, "rejected_unsupported_claims", 2))
        self.assertEqual(chat.call_count, 3)

    def test_verifier_checks_each_claim_even_when_marker_exists(self):
        draft = RIGHT + " The instructor is Albert Einstein."
        with patch.object(rag, "_groq_chat", side_effect=[
            verdict(False, ["Uncited instructor claim."], RIGHT), APPROVE,
        ]):
            self.assertEqual(rag._validate_with_retry(QUESTION, draft, self.sources), (RIGHT, "verified_supported", [], 1))

    def test_invalid_source_map_refused_before_model_call(self):
        bad = [self.sources[0], {**self.sources[1], "reference": "[S1]"}]
        with patch.object(rag, "_groq_chat") as chat:
            answer, status, _, corrections = rag._validate_with_retry(QUESTION, RIGHT, bad)
        self.assertEqual((answer, status, corrections), (rag.UNVERIFIED_ANSWER, "rejected_invalid_citations", 0))
        chat.assert_not_called()

    def test_full_bounded_excerpts_consistent_across_all_phases(self):
        chunks = [{**CHUNKS[0], "text": "x" * 800 + FEE}, CHUNKS[1]]
        with patch.object(rag, "_groq_chat", side_effect=[STRUCTURED_WRONG, REJECT, APPROVE]) as chat:
            draft, sources = rag._generate_answer(QUESTION, chunks)
            result = rag._validate_with_retry(QUESTION, draft, sources)
        self.assertEqual(result, (RIGHT, "verified_supported", [], 1))
        maps = [
            json.loads(call.args[1].split("EVIDENCE MAP (JSON):\n", 1)[1])
            for call in chat.call_args_list
        ]
        self.assertEqual(maps[0], maps[1])
        self.assertEqual(maps[1], maps[2])
        self.assertIn(FEE, maps[0][0]["excerpt"])
        self.assertEqual(sources[0]["excerpt"], maps[0][0]["excerpt"])
        self.assertEqual([x["reference"] for x in maps[0]], ["[S1]", "[S2]"])

    def test_sequential_pipeline_preserves_sources_and_reranker(self):
        state = {"user_id": 1, "question": QUESTION, "top_k": 2, "workflow": [], "metrics": {}}
        with patch.object(rag, "_rewrite_queries", return_value=([QUESTION], "test")), \
             patch.object(rag, "_hybrid_retrieve", return_value=(CHUNKS, {"hybrid_candidates": 2})), \
             patch.object(rag, "_rerank", return_value=(CHUNKS, "FlashRank ms-marco-MiniLM-L-12-v2")), \
             patch.object(rag, "_groq_chat", side_effect=[STRUCTURED_WRONG, REJECT, APPROVE]):
            result = rag._run_sequential(state)
        self.assertEqual(result["answer"], RIGHT)
        self.assertEqual(result["grounding_status"], "verified_supported")
        self.assertEqual(result["sources"], self.sources)
        self.assertEqual(result["metrics"]["citation_corrections"], 1)
        self.assertTrue(result["metrics"]["reranker"].startswith("FlashRank"))
        self.assertIn("1/2", result["workflow"][-1]["detail"])

    @unittest.skipUnless(rag.LANGGRAPH_AVAILABLE, "LangGraph not installed in this test environment")
    def test_langgraph_pipeline_uses_same_retry_loop(self):
        state = {"user_id": 1, "question": QUESTION, "top_k": 2, "workflow": [], "metrics": {}}
        with patch.object(rag, "_rewrite_queries", return_value=([QUESTION], "test")), \
             patch.object(rag, "_hybrid_retrieve", return_value=(CHUNKS, {"hybrid_candidates": 2})), \
             patch.object(rag, "_rerank", return_value=(CHUNKS, "FlashRank ms-marco-MiniLM-L-12-v2")), \
             patch.object(rag, "_groq_chat", side_effect=[STRUCTURED_WRONG, REJECT, APPROVE]):
            result = rag._build_graph().invoke(state)
        self.assertEqual(result["answer"], RIGHT)
        self.assertEqual(result["grounding_status"], "verified_supported")
        self.assertEqual(result["sources"], self.sources)
        self.assertEqual(result["metrics"]["citation_corrections"], 1)
        self.assertIn("1/2", result["workflow"][-1]["detail"])


if __name__ == "__main__":
    unittest.main()
