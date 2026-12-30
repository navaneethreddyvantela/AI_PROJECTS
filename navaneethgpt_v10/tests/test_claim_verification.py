"""Regression tests for the live v10 refund-policy false positive."""
import json
import unittest
from unittest.mock import patch
from backend.app import agentic_rag as rag, claim_verifier as cv

EARLY = "A learner who cancels at least seven calendar days before the first class receives a full refund, less a fixed INR 200 administration fee."
LATE = "A cancellation received fewer than seven calendar days before the first class is eligible for a 50 percent refund."
WRONG = "Cancellations made at least seven calendar days before the first class qualify for a 50% refund. [S1]"
RIGHT = "Cancellations made at least seven calendar days before the first class receive a full refund minus INR 200. [S1]"
LATE_RIGHT = "Cancellations made fewer than seven calendar days before the first class qualify for a 50% refund. [S1]"
CHUNKS = [
    {"document_id":"policy", "file_name":"test.pdf", "page_number":3, "text": EARLY+" "+LATE},
    {"document_id":"policy", "file_name":"test.pdf", "page_number":4, "text":"The SparkStart fee is INR 4,800."},
]
APPROVED = ("verified_supported", [], "")
QUESTION = "Summarize the refund policy."


def audit(quote=EARLY, ref="S1", supported=True, index=1):
    return json.dumps({"checks":[{"claim_index":index,"supported":supported,"evidence":[{"source_id":ref,"quote":quote}],"reason":""}]})


class ClaimVerificationTests(unittest.TestCase):
    def setUp(self):
        self.evidence, self.sources = rag._build_context(CHUNKS)

    def test_actual_wrong_refund_is_rejected_even_with_both_rules_in_same_source(self):
        with patch.object(rag,"_verify_once",return_value=APPROVED) as whole, patch.object(rag,"_groq_chat") as chat:
            status, issues, _ = cv.verify_research_answer(QUESTION, WRONG, self.evidence)
        self.assertEqual(status,"rejected_unsupported_claims")
        self.assertIn("numeric condition",issues[0])
        whole.assert_not_called()
        chat.assert_not_called()

    def test_valid_early_refund_passes_both_verifiers(self):
        with patch.object(rag,"_verify_once",return_value=APPROVED) as whole, patch.object(rag,"_groq_chat",return_value=audit()) as chat:
            self.assertEqual(cv.verify_research_answer(QUESTION,RIGHT,self.evidence), APPROVED)
        whole.assert_called_once()
        chat.assert_called_once()

    def test_valid_late_refund_passes(self):
        with patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",return_value=audit(LATE)):
            self.assertEqual(cv.verify_research_answer(QUESTION,LATE_RIGHT,self.evidence), APPROVED)

    def test_wrong_quote_cannot_pass_even_when_model_approves(self):
        with patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",return_value=audit("Fabricated evidence.")):
            self.assertEqual(cv.verify_research_answer(QUESTION,RIGHT,self.evidence)[0],"rejected_unsupported_claims")

    def test_numbers_must_be_in_exact_quote(self):
        with patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",return_value=audit("receives a full refund")):
            self.assertEqual(cv.verify_research_answer(QUESTION,RIGHT,self.evidence)[0],"rejected_unsupported_claims")

    def test_wrong_source_quote_rejected(self):
        with patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",return_value=audit("The SparkStart fee is INR 4,800.","S2")):
            self.assertEqual(cv.verify_research_answer(QUESTION,RIGHT,self.evidence)[0],"rejected_unsupported_claims")

    def test_missing_or_malformed_claim_review_is_fail_closed(self):
        for raw in ("{}", '{"checks":[]}', audit(index=99), "not JSON"):
            with self.subTest(raw=raw), patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",return_value=raw):
                self.assertEqual(cv.verify_research_answer(QUESTION,RIGHT,self.evidence)[0],"rejected_verifier_unavailable")

    def test_structured_correction_respects_existing_retry_loop(self):
        repaired = json.dumps({"claims":[{"text":RIGHT.rsplit(" [S1]",1)[0],"source_ids":["S1"]}]})
        with patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",side_effect=[repaired,audit()]) as chat:
            answer,status,_,corrections = rag._validate_with_retry(QUESTION,WRONG,self.sources,verifier=cv.verify_research_answer)
        self.assertEqual((answer,status,corrections),(RIGHT,"verified_supported",1))
        self.assertEqual(chat.call_count,2)

    def test_bad_repeated_corrections_withheld_after_two(self):
        repeated = json.dumps({"claims":[{"text":WRONG.rsplit(" [S1]",1)[0],"source_ids":["S1"]}]})
        with patch.object(rag,"_groq_chat",return_value=repeated) as chat:
            answer,status,_,corrections = rag._validate_with_retry(QUESTION,WRONG,self.sources,verifier=cv.verify_research_answer)
        self.assertEqual((answer,status,corrections),(rag.UNVERIFIED_ANSWER,"rejected_unsupported_claims",2))
        self.assertEqual(chat.call_count,2)

    def test_unavailable_audit_withholds_after_original_approval(self):
        with patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",side_effect=RuntimeError("offline")):
            answer,status,_,corrections = rag._validate_with_retry(QUESTION,RIGHT,self.sources,verifier=cv.verify_research_answer)
        self.assertEqual((answer,status,corrections),(rag.UNVERIFIED_ANSWER,"rejected_verifier_unavailable",0))

    def test_all_claims_independently_covered(self):
        draft=RIGHT+"\nThe SparkStart fee is INR 4,800. [S2]"
        checks=json.loads(audit())["checks"]+json.loads(audit("The SparkStart fee is INR 4,800.","S2",index=2))["checks"]
        with patch.object(rag,"_verify_once",return_value=APPROVED), patch.object(rag,"_groq_chat",return_value=json.dumps({"checks":checks})):
            self.assertEqual(cv.verify_research_answer(QUESTION,draft,self.evidence),APPROVED)

    def test_non_research_qa_uses_original_verifier(self):
        with patch.object(rag,"_groq_chat",return_value='{"supported":true,"unsupported_claims":[],"corrected_answer":""}'):
            self.assertEqual(rag._validate_with_retry(QUESTION,RIGHT,self.sources),(RIGHT,"verified_supported",[],0))


if __name__=="__main__":
    unittest.main()
