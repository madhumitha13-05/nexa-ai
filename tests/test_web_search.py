import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from faq_matching import GROQ_AI_ROUTE, KNOWLEDGE_BASE_ROUTE
from nexa_config import MissingApiKeyError
from web_search import (
    MAX_DISPLAYED_SOURCES,
    TAVILY_WEB_SEARCH_ROUTE,
    TavilySearchOutcome,
    WebSource,
    build_search_evidence,
    is_freshness_question,
    is_official_source,
    normalize_tavily_results,
    sanitize_web_answer,
    search_for_turn,
    search_tavily,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def source(title: str, url: str, content: str) -> WebSource:
    return WebSource(title=title, url=url, content=content)


class FreshnessDetectionTests(unittest.TestCase):
    def test_detects_temporal_and_changing_information_requests(self) -> None:
        questions = (
            "What is the latest version of Python?",
            "What are the current UPI rules?",
            "Any recent news about the service?",
            "When is the application deadline?",
            "What is the current application fee?",
            "Is the service currently available?",
        )

        for question in questions:
            with self.subTest(question=question):
                self.assertTrue(is_freshness_question(question))

    def test_static_faq_question_is_not_freshness_routed(self) -> None:
        self.assertFalse(
            is_freshness_question(
                "What should I do if my UPI payment is pending?"
            )
        )


class TavilyResultTests(unittest.TestCase):
    def test_only_http_sources_are_deduplicated_and_official_sources_preferred(self) -> None:
        results = [
            {
                "title": "General source",
                "url": "https://example.com/info",
                "content": "General answer.",
            },
            {
                "title": "Official policy",
                "url": "https://service.gov/policy",
                "content": "Official answer.",
            },
            {
                "title": "Duplicate official policy",
                "url": "https://service.gov/policy/#current",
                "content": "Duplicate result.",
            },
            {
                "title": "Unsafe scheme",
                "url": "javascript:alert(1)",
                "content": "Should not be included.",
            },
            {
                "title": "Credential URL",
                "url": "https://user:pass@example.com/private",
                "content": "Should not be included.",
            },
        ]

        normalized = normalize_tavily_results({"results": results})

        self.assertEqual(len(normalized), 2)
        self.assertEqual(normalized[0].title, "Official policy")
        self.assertEqual(
            normalized[0].url,
            "https://service.gov/policy",
        )
        self.assertTrue(is_official_source(normalized[0].url))

    def test_result_limit_is_applied_after_official_source_ranking(self) -> None:
        results = [
            {
                "title": f"General {index}",
                "url": f"https://example{index}.com/article",
                "content": "Article.",
            }
            for index in range(MAX_DISPLAYED_SOURCES + 1)
        ]
        results.append(
            {
                "title": "Official",
                "url": "https://agency.gov/notice",
                "content": "Official notice.",
            }
        )

        normalized = normalize_tavily_results(
            {"results": results},
            max_sources=MAX_DISPLAYED_SOURCES,
        )

        self.assertEqual(len(normalized), MAX_DISPLAYED_SOURCES)
        self.assertEqual(normalized[0].title, "Official")

    def test_tavily_query_is_only_the_user_prompt(self) -> None:
        client = Mock()
        client.search.return_value = {"results": []}

        with patch("web_search.TavilyClient", return_value=client):
            outcome = search_tavily(
                "What are the latest account recovery rules?",
                "test-placeholder",
            )

        self.assertEqual(outcome.sources, ())
        client.search.assert_called_once_with(
            query="What are the latest account recovery rules?",
            topic="general",
            search_depth="basic",
            max_results=8,
            include_answer=False,
        )

    def test_news_queries_use_tavily_news_topic(self) -> None:
        client = Mock()
        client.search.return_value = {"results": []}

        with patch("web_search.TavilyClient", return_value=client):
            search_tavily("What is the latest news today?", "test-placeholder")

        self.assertEqual(client.search.call_args.kwargs["topic"], "news")

    def test_same_turn_uses_cached_result_instead_of_searching_again(self) -> None:
        outcome = TavilySearchOutcome(
            sources=(source("Official", "https://agency.gov/a", "Evidence."),)
        )
        cache: dict[str, TavilySearchOutcome] = {}

        with patch("web_search.search_tavily", return_value=outcome) as search:
            first = search_for_turn("latest rule", "test-placeholder", "turn-1", cache)
            second = search_for_turn("latest rule", "test-placeholder", "turn-1", cache)

        self.assertIs(first, second)
        search.assert_called_once()

    def test_search_failure_is_cached_and_does_not_expose_exception(self) -> None:
        cache: dict[str, TavilySearchOutcome] = {}

        with patch(
            "web_search.search_tavily",
            side_effect=RuntimeError("sensitive exception details"),
        ) as search:
            first = search_for_turn("latest rule", "test-placeholder", "turn-1", cache)
            second = search_for_turn("latest rule", "test-placeholder", "turn-1", cache)

        self.assertTrue(first.failed)
        self.assertEqual(first.sources, ())
        self.assertIs(first, second)
        self.assertNotIn("sensitive exception", repr(first))
        search.assert_called_once()

    def test_synthesis_evidence_uses_result_content_without_links(self) -> None:
        evidence = build_search_evidence(
            (source("Official page", "https://agency.gov/policy", "The policy applies."),)
        )

        self.assertIn("Official page", evidence)
        self.assertIn("The policy applies.", evidence)
        self.assertNotIn("https://", evidence)

    def test_model_links_and_citations_are_removed_before_display(self) -> None:
        answer = sanitize_web_answer(
            "Check [this source](https://invented.example/path) [1]. "
            "More at https://invented.example/other. "
            "See [another source][2].\n[2]: /invented-path"
        )

        self.assertNotIn("https://", answer)
        self.assertNotIn("[1]", answer)
        self.assertNotIn("/invented-path", answer)
        self.assertIn("this source", answer)


class FreshnessRoutingAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sources = (
            source(
                "Official current policy",
                "https://agency.gov/policy",
                "The current policy takes effect next month.",
            ),
        )

    def test_freshness_route_precedes_faq_matching_and_synthesizes_search_evidence(
        self,
    ) -> None:
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(
                message=SimpleNamespace(
                    content="The policy takes effect next month. [1]"
                )
            )
        ]
        question = "What is the current process for following up on a refund?"

        with (
            patch("faq_chat.get_api_key", side_effect=lambda name, **_: {
                "TAVILY_API_KEY": "tavily-placeholder",
                "GROQ_API_KEY": "groq-placeholder",
            }[name]),
            patch(
                "faq_chat.match_faq",
                side_effect=AssertionError("Freshness routing must precede FAQ matching"),
            ) as faq_match,
            patch(
                "faq_chat.search_for_turn",
                return_value=TavilySearchOutcome(sources=self.sources),
            ) as tavily_search,
            patch("faq_chat.Groq", return_value=client),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value(question).run()

        self.assertFalse(app.exception)
        faq_match.assert_not_called()
        tavily_search.assert_called_once()
        self.assertEqual(tavily_search.call_args.args[0], question)
        self.assertTrue(tavily_search.call_args.args[2])
        self.assertNotIn("turn_id", app.session_state["messages"][0])
        groq_messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertIn("The current policy takes effect next month.", groq_messages[0]["content"])
        self.assertEqual(groq_messages[1]["content"], question)
        self.assertEqual(len(groq_messages), 2)

        assistant_message = app.session_state["messages"][-1]
        self.assertEqual(assistant_message["route"], TAVILY_WEB_SEARCH_ROUTE)
        self.assertEqual(
            assistant_message["sources"],
            [{"title": "Official current policy", "url": "https://agency.gov/policy"}],
        )
        self.assertNotIn("[1]", assistant_message["content"])
        self.assertTrue(
            any("Official current policy" in item.value for item in app.markdown)
        )

    def test_missing_tavily_key_reports_unverified_without_groq_fallback(self) -> None:
        def missing_tavily_key(name: str, **_: object) -> str:
            if name == "TAVILY_API_KEY":
                raise MissingApiKeyError(name)
            return "groq-placeholder"

        with (
            patch("faq_chat.get_api_key", side_effect=missing_tavily_key),
            patch("faq_chat.search_for_turn") as tavily_search,
            patch("faq_chat.Groq") as groq,
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value("What are the current UPI rules?").run()

        self.assertFalse(app.exception)
        tavily_search.assert_not_called()
        groq.assert_not_called()
        message = app.session_state["messages"][-1]
        self.assertEqual(message["route"], TAVILY_WEB_SEARCH_ROUTE)
        self.assertIn("couldn't verify current information", message["content"])

    def test_empty_results_report_unverified_without_groq_fallback(self) -> None:
        with (
            patch("faq_chat.get_api_key", return_value="tavily-placeholder"),
            patch("faq_chat.search_for_turn", return_value=TavilySearchOutcome(())),
            patch("faq_chat.Groq") as groq,
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value("What are the current UPI rules?").run()

        self.assertFalse(app.exception)
        groq.assert_not_called()
        message = app.session_state["messages"][-1]
        self.assertEqual(message["route"], TAVILY_WEB_SEARCH_ROUTE)
        self.assertIn("didn't return useful", message["content"])
        self.assertNotIn("sources", message)

    def test_tavily_failure_reports_unverified_without_groq_fallback(self) -> None:
        with (
            patch("faq_chat.get_api_key", return_value="tavily-placeholder"),
            patch(
                "faq_chat.search_for_turn",
                return_value=TavilySearchOutcome((), failed=True),
            ),
            patch("faq_chat.Groq") as groq,
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value("What are the current UPI rules?").run()

        self.assertFalse(app.exception)
        groq.assert_not_called()
        self.assertIn(
            "web search is unavailable",
            app.session_state["messages"][-1]["content"],
        )

    def test_rerunning_after_submission_does_not_repeat_search_or_synthesis(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="Current summary."))
        ]
        with (
            patch("faq_chat.get_api_key", return_value="test-placeholder"),
            patch(
                "faq_chat.search_for_turn",
                return_value=TavilySearchOutcome(sources=self.sources),
            ) as tavily_search,
            patch("faq_chat.Groq", return_value=client),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value("What are the current UPI rules?").run()
            app.run()

        self.assertFalse(app.exception)
        tavily_search.assert_called_once()
        client.chat.completions.create.assert_called_once()

    def test_old_route_metadata_and_nonfresh_routes_remain_supported(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py"))
        app.session_state["messages"] = [
            {"role": "user", "content": "Old prompt"},
            {"role": "assistant", "content": "Old answer", "route": GROQ_AI_ROUTE},
        ]
        app.run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["messages"][-1]["route"], GROQ_AI_ROUTE)
        self.assertNotEqual(KNOWLEDGE_BASE_ROUTE, TAVILY_WEB_SEARCH_ROUTE)

    def test_application_metadata_is_not_sent_as_groq_chat_fields(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="General response."))
        ]
        with (
            patch("faq_chat.get_api_key", return_value="test-placeholder"),
            patch("faq_chat.Groq", return_value=client),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value(
                "What should I do if my UPI payment is pending?"
            ).run()
            app.chat_input[0].set_value("What does a CPU do?").run()

        self.assertFalse(app.exception)
        groq_messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertTrue(
            all(set(message) == {"role", "content"} for message in groq_messages)
        )


if __name__ == "__main__":
    unittest.main()
