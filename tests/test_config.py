import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.errors import StreamlitSecretNotFoundError
from streamlit.testing.v1 import AppTest

from nexa_config import MissingApiKeyError, _read_streamlit_secret, get_api_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ApiKeyConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()

    def tearDown(self) -> None:
        self.environment.stop()

    def test_environment_variable_takes_precedence_over_dotenv_and_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dotenv_path = Path(temporary_directory) / ".env"
            dotenv_path.write_text("GROQ_API_KEY=dotenv-placeholder\n", encoding="utf-8")
            os.environ["GROQ_API_KEY"] = "environment-placeholder"

            with patch(
                "nexa_config._read_streamlit_secret",
                return_value="cloud-placeholder",
            ):
                value = get_api_key("GROQ_API_KEY", dotenv_path=dotenv_path)

        self.assertTrue(value == "environment-placeholder")

    def test_dotenv_file_is_loaded_when_environment_variable_is_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dotenv_path = Path(temporary_directory) / ".env"
            dotenv_path.write_text("GROQ_API_KEY=dotenv-placeholder\n", encoding="utf-8")

            with patch("nexa_config._read_streamlit_secret", return_value=None):
                value = get_api_key("GROQ_API_KEY", dotenv_path=dotenv_path)

        self.assertTrue(value == "dotenv-placeholder")

    def test_streamlit_secret_is_used_when_environment_and_dotenv_are_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dotenv_path = Path(temporary_directory) / "missing.env"
            with patch(
                "nexa_config.st",
                SimpleNamespace(secrets={"TAVILY_API_KEY": "cloud-placeholder"}),
            ):
                value = get_api_key("TAVILY_API_KEY", dotenv_path=dotenv_path)

        self.assertTrue(value == "cloud-placeholder")

    def test_streamlit_secret_takes_precedence_over_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dotenv_path = Path(temporary_directory) / ".env"
            dotenv_path.write_text("TAVILY_API_KEY=dotenv-placeholder\n", encoding="utf-8")
            with patch(
                "nexa_config.st",
                SimpleNamespace(secrets={"TAVILY_API_KEY": "cloud-placeholder"}),
            ):
                value = get_api_key("TAVILY_API_KEY", dotenv_path=dotenv_path)

        self.assertTrue(value == "cloud-placeholder")

    def test_missing_streamlit_secrets_are_treated_as_unconfigured(self) -> None:
        missing_secrets = SimpleNamespace(
            get=Mock(
                side_effect=StreamlitSecretNotFoundError("No test secrets configured")
            )
        )
        with patch(
            "nexa_config.st",
            SimpleNamespace(secrets=missing_secrets),
        ):
            self.assertIsNone(_read_streamlit_secret("GROQ_API_KEY"))

    def test_missing_key_raises_a_safe_configuration_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dotenv_path = Path(temporary_directory) / "missing.env"
            with patch("nexa_config._read_streamlit_secret", return_value=None):
                with self.assertRaises(MissingApiKeyError) as raised:
                    get_api_key("GROQ_API_KEY", dotenv_path=dotenv_path)

        self.assertIn("GROQ_API_KEY", str(raised.exception))
        self.assertIn("Streamlit secrets", str(raised.exception))

    def test_missing_tavily_key_raises_a_safe_configuration_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dotenv_path = Path(temporary_directory) / "missing.env"
            with patch("nexa_config._read_streamlit_secret", return_value=None):
                with self.assertRaises(MissingApiKeyError) as raised:
                    get_api_key("TAVILY_API_KEY", dotenv_path=dotenv_path)

        self.assertIn("TAVILY_API_KEY", str(raised.exception))

    def test_unknown_key_names_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            get_api_key("UNSUPPORTED_API_KEY")


class GroqAppConfigurationTests(unittest.TestCase):
    def test_missing_groq_key_does_not_stop_the_app_and_reports_configuration_error(
        self,
    ) -> None:
        with patch(
            "faq_chat.get_api_key",
            side_effect=MissingApiKeyError("GROQ_API_KEY is missing."),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            self.assertFalse(app.exception)

            app.chat_input[0].set_value(
                "What does a CPU do inside a computer?"
            ).run()

        self.assertFalse(app.exception)
        self.assertTrue(
            any("GROQ_API_KEY" in error.value for error in app.error)
        )

    def test_existing_groq_chat_still_sends_a_request_and_displays_the_reply(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="mock response"))
        ]

        with (
            patch("faq_chat.get_api_key", return_value="test-placeholder"),
            patch("faq_chat.Groq", return_value=client),
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "nexa_ai_app.py")).run()
            self.assertFalse(app.exception)

            app.chat_input[0].set_value(
                "What does a CPU do inside a computer?"
            ).run()

        self.assertFalse(app.exception)
        client.chat.completions.create.assert_called_once()
        self.assertTrue(app.session_state["messages"][-1]["content"] == "mock response")


if __name__ == "__main__":
    unittest.main()
