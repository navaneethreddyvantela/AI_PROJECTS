import unittest
from unittest.mock import patch
from types import SimpleNamespace
from backend.app import agentic_rag as rag, research, claim_verifier as cv

FOCUS = "Summarize only the early cancellation refund policy."
EARLY = "A learner who cancels at least seven calendar days before the first class receives a full refund, less a fixed INR 200 administration fee."
LATE = "A cancellation received fewer than seven calendar days before the first class is eligible for a 50 percent refund."
TEXTS = [
    "About the lab and location.", "Staff and opening hours.", "Courses and weekly schedule.",
    "Course eligibility and projects.", "Attendance and certification.",
    EARLY + " " + LATE,
    LATE + " Equipment deposits and loans.",
    "Accessibility and learner support.", "Safety and privacy.",
    "Calendar and events.", "How early must a learner cancel to qualify for the full refund? At least seven days.",
]
ROWS = [{"document_id":"d","file_name":"test.pdf","page_number":i//3+1,"chunk_index":i,"text":t} for i,t in enumerate(TEXTS)]


class FakeRateLimit(Exception):
    def __init__(self, delay=None):
        self.response=SimpleNamespace(headers={} if delay is None else {"retry-after":str(delay)})
        super().__init__("rate limit")


class ResearchThrottleTests(unittest.TestCase):
    def test_topic_ranking_recovers_chunk_omitted_by_page_sampling(self):
        self.assertNotIn(5, [r["chunk_index"] for r in research._spread(ROWS,10)])
        ranked=research._topic_sample(ROWS,research._focus_query(FOCUS),4)
        self.assertIn(5,[r["chunk_index"] for r in ranked])
        self.assertLessEqual(len(ranked),4)
        self.assertTrue(all(r["retrieval_methods"]==["topic bm25"] for r in ranked))

    def test_generic_summary_keeps_page_spread(self):
        self.assertEqual(research._focus_query("Summarize the main points of this document."),"")
        self.assertEqual(len(research._spread(ROWS,10)),10)

    def test_no_topic_hit_does_not_pad_with_unrelated_evidence(self):
        self.assertEqual(research._topic_sample(ROWS,"astronauts spaceships",4),[])

    def test_focused_summary_calls_strict_verifier_with_selected_passages(self):
        with patch.object(rag,"GROQ_API_KEY","mock"), patch.object(rag,"_scroll_user_chunks",return_value=ROWS), \
             patch.object(rag,"_generate_answer",side_effect=lambda q,rows:("Full refund minus INR 200. [S1]",rag._build_context(rows)[1])), \
             patch.object(rag,"_validate_with_retry",return_value=("Full refund minus INR 200. [S1]","verified_supported",[],0)) as verify:
            result=research.research_answer(1,FOCUS,["d"],"summary",10)
        self.assertLessEqual(result["retrieved_count"],4)
        self.assertTrue(any(EARLY in item["excerpt"] for item in result["sources"]))
        self.assertIs(verify.call_args.kwargs["verifier"],cv.verify_research_answer)
        self.assertIn("Topic BM25",result["metrics"]["reranker"])

    def test_one_rate_retry_honors_header(self):
        calls=iter([FakeRateLimit(3),"ok"])
        def send():
            current=next(calls)
            if isinstance(current,Exception): raise current
            return current
        with rag.research_budget(focused=True) as budget, patch.object(rag.time,"sleep") as sleep:
            self.assertEqual(rag._call_with_rate_limit(send,FakeRateLimit),"ok")
            self.assertEqual(budget["retry_remaining"],0)
            self.assertEqual(budget["waited_seconds"],3)
            sleep.assert_called_once_with(3)
            with self.assertRaises(rag.GroqRateLimitError):
                rag._call_with_rate_limit(lambda: (_ for _ in ()).throw(FakeRateLimit(1)),FakeRateLimit)
            self.assertEqual(sleep.call_count,1)

    def test_long_provider_delay_does_not_sleep_or_retry(self):
        with rag.research_budget() as budget, patch.object(rag.time,"sleep") as sleep:
            with self.assertRaisesRegex(rag.GroqRateLimitError,"120 seconds"):
                rag._call_with_rate_limit(lambda: (_ for _ in ()).throw(FakeRateLimit(120)),FakeRateLimit)
            self.assertEqual(budget["retry_remaining"],1)
            sleep.assert_not_called()

    def test_qa_defaults_no_extra_retry(self):
        self.assertIsNone(rag._RESEARCH_BUDGET.get())
        with patch.object(rag.time,"sleep") as sleep:
            with self.assertRaises(rag.GroqRateLimitError):
                rag._call_with_rate_limit(lambda: (_ for _ in ()).throw(FakeRateLimit(1)),FakeRateLimit)
            sleep.assert_not_called()

    def test_rate_limit_audit_message_never_releases_unverified_answer(self):
        _, sources=rag._build_context([ROWS[5]])
        draft=EARLY+" [S1]"
        with patch.object(rag,"_verify_once",return_value=("verified_supported",[],"")),\
             patch.object(rag,"_groq_chat",side_effect=rag.GroqRateLimitError("Groq rate limit reached. Retry after about 60 seconds.")):
            answer,status,issues,_=rag._validate_with_retry(FOCUS,draft,sources,verifier=cv.verify_research_answer)
        self.assertEqual(answer,rag.UNVERIFIED_ANSWER)
        self.assertEqual(status,"rejected_verifier_unavailable")
        self.assertIn("rate limit",issues[0])


if __name__=="__main__":
    unittest.main()
