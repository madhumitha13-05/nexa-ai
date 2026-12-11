import os
from pathlib import Path
from typing import Final

import streamlit as st
from dotenv import dotenv_values
from streamlit.errors import StreamlitSecretNotFoundError

SUPPORTED_API_KEYS: Final = frozenset({"GROQ_API_KEY", "TAVILY_API_KEY"})


class MissingApiKeyError(RuntimeError):
    def __init__(self, name: str) -> None:
        super().__init__(
            f"{name} is missing. Set it in an environment variable, the local .env "
            "file, or Streamlit secrets."
        )


def _read_streamlit_secret(name: str) -> object | None:
    try:
        return st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None


def get_api_key(name: str, *, dotenv_path: Path | None = None) -> str:
    if name not in SUPPORTED_API_KEYS:
        raise ValueError(f"Unsupported API key name: {name}")

    value = os.environ.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()

    secret_value = _read_streamlit_secret(name)
    if isinstance(secret_value, str) and secret_value.strip():
        return secret_value.strip()

    dotenv_value = dotenv_values(
        dotenv_path or Path(__file__).with_name(".env")
    ).get(name)
    if isinstance(dotenv_value, str) and dotenv_value.strip():
        return dotenv_value.strip()

    raise MissingApiKeyError(name)
