import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from faq_matching import (
    GROQ_AI_ROUTE,
    KNOWLEDGE_BASE_ROUTE,
    FAQEntry,
    match_faq,
    parse_faq_entries,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_project_faq() -> tuple[FAQEntry, ...]:
    content = (PROJECT_ROOT / "nexa_knowledge_base.txt").read_text(
        encoding="utf-8"
    )
    return parse_faq_entries(content)


class FAQParsingAndMatchingTests(unittest.TestCase):
    def test_parser_reads_all_existing_faq_question_answer_blocks(self) -> None:
        entries = load_project_faq()

        self.assertEqual(len(entries), 20)
        self.assertEqual(
            entries[0].question,
            "My UPI payment is pending. What should I do?",
        )
        self.assertTrue(entries[0].answer.startswith("1. Open the UPI or bank app"))
        self.assertFalse(any("OFFICIAL AND REFERENCE SOURCES" in e.answer for e in entries))

    def test_confident_match_normalizes_case_and_punctuation(self) -> None:
        match = match_faq(
            "What should I do if my UPI payment is pending?",
            load_project_faq(),
        )

        self.assertIsNotNone(match)
        self.assertEqual(match.question, "My UPI payment is pending. What should I do?")
        self.assertTrue(match.answer.startswith("1. Open the UPI or bank app"))

    def test_question_and_answer_keywords_support_a_clear_paraphrase(self) -> None:
        match = match_faq(
            "My payment failed and money was debited",
            load_project_faq(),
        )

        self.assertIsNotNone(match)
        self.assertIn("The payment failed", match.question)

    def test_wifi_contractions_and_hyphenation_are_normalized(self) -> None:
        match = match_faq("WiFi isn't working", load_project_faq())

        self.assertIsNotNone(match)
        self.assertEqual(match.question, "Wi-Fi or mobile internet is not working.")

    def test_broad_ambiguous_and_unmatched_questions_return_no_faq(self) -> None:
        entries = load_project_faq()

        self.assertIsNone(match_faq("I have a payment issue", entries))
        self.assertIsNone(match_faq("What does a CPU do?", entries))

    def test_close_candidates_are_treated_as_ambiguous(self) -> None:
        entries = (
            FAQEntry("How do I report a payment issue?", "Use the official app."),
            FAQEntry("How do I resolve a payment issue?", "Contact your provider."),
        )

        self.assertIsNone(match_faq("payment issue", entries))


class FAQChatRoutingTests(unittest.TestCase):
    def test_faq_match_avoids_groq_and_stores_knowledge_base_route(self) -> None:
        with (
            patch(
                "faq_chat.get_api_key",
                side_effect=AssertionError("FAQ route should not request an API key"),
            ) as get_api_key,
            patch("faq_chat.Groq") as groq_client,
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value(
                "What should I do if my UPI payment is pending?"
            ).run()

        self.assertFalse(app.exception)
        get_api_key.assert_not_called()
        groq_client.assert_not_called()
        self.assertTrue(
            app.session_state["messages"][-1]["route"] == KNOWLEDGE_BASE_ROUTE
        )
        self.assertTrue(
            app.session_state["messages"][-1]["content"].startswith(
                "1. Open the UPI or bank app"
            )
        )

    def test_unmatched_question_uses_groq_and_stores_groq_route(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="mock general answer"))
        ]

        with (
            patch("faq_chat.get_api_key", return_value="test-placeholder"),
            patch("faq_chat.Groq", return_value=client),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value("What does a CPU do?").run()

        self.assertFalse(app.exception)
        client.chat.completions.create.assert_called_once()
        self.assertTrue(
            app.session_state["messages"][-1]["route"] == GROQ_AI_ROUTE
        )

    def test_ambiguous_faq_question_uses_groq(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="mock general answer"))
        ]

        with (
            patch("faq_chat.get_api_key", return_value="test-placeholder"),
            patch("faq_chat.Groq", return_value=client),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.chat_input[0].set_value("I have a payment issue").run()

        self.assertFalse(app.exception)
        client.chat.completions.create.assert_called_once()
        self.assertTrue(
            app.session_state["messages"][-1]["route"] == GROQ_AI_ROUTE
        )

    def test_older_chat_history_without_route_metadata_still_renders(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py"))
        app.session_state["messages"] = [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]
        app.run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["messages"]), 2)

    def test_quick_action_still_submits_the_selected_prompt(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="mock quick-action answer"))
        ]

        with (
            patch("faq_chat.get_api_key", return_value="test-placeholder"),
            patch("faq_chat.Groq", return_value=client),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            app.button(key="quick_action_0").click().run()

        self.assertFalse(app.exception)
        self.assertTrue(
            app.session_state["messages"][0]["content"].startswith(
                "What should I do if a UPI payment is pending"
            )
        )
        self.assertTrue(
            app.session_state["messages"][-1]["route"] == GROQ_AI_ROUTE
        )


if __name__ == "__main__":
    unittest.main()
