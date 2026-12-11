import re
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import streamlit as st
from tavily import TavilyClient

MAX_DISPLAYED_SOURCES = 5
MAX_SEARCH_RESULTS = 8
MAX_CACHED_SEARCHES = 5
TAVILY_WEB_SEARCH_ROUTE = "Tavily Web Search"

_FRESHNESS_CUE = re.compile(
    r"\b(?:"
    r"latest|current(?:ly)?|recent(?:ly)?|today|tonight|"
    r"this\s+(?:week|month|year)|as\s+of|right\s+now|at\s+present|"
    r"up[\s-]+to[\s-]+date|breaking(?:\s+news)?|news|headlines|"
    r"deadline|due\s+date|closing\s+date|application\s+period|"
    r"fees?|prices?|pricing|costs?|rates?|availability|available|"
    r"in\s+stock|out\s+of\s+stock|open\s+now|opening\s+hours|"
    r"polic(?:y|ies)|regulations?|rules?|guidelines?|outages?|"
    r"release(?:s)?|versions?|"
    r"(?:is|are)\s+still\s+(?:valid|available|in\s+effect)|"
    r"has\s+.+\s+changed|have\s+.+\s+changed"
    r")\b",
    re.IGNORECASE,
)
_NEWS_CUE = re.compile(
    r"\b(?:news|headlines|breaking|reported|announced|announcement)\b",
    re.IGNORECASE,
)
_URL_PATTERN = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\(([^)]*)\)")
_REFERENCE_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\[([^\]]*)\]")
_REFERENCE_DEFINITION_PATTERN = re.compile(r"(?m)^\s*\[[^\]]+\]:\s*\S+.*$")
_CITATION_PATTERN = re.compile(
    r"\[(?:source\s*)?\d+\]|\(source\s+\d+\)|【\d+】",
    re.IGNORECASE,
)
_MARKDOWN_SPECIALS = re.compile(r"([\\`*_{}\[\]()#+\-.!|>])")


@dataclass(frozen=True)
class WebSource:
    title: str
    url: str
    content: str

    def metadata(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url}


@dataclass(frozen=True)
class TavilySearchOutcome:
    sources: tuple[WebSource, ...]
    failed: bool = False


def is_freshness_question(question: str) -> bool:
    return bool(_FRESHNESS_CUE.search(question))


def _validated_url(url: object) -> tuple[str, str] | None:
    if not isinstance(url, str) or not url or any(
        character.isspace() or ord(character) < 32 for character in url
    ):
        return None
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.netloc
        or hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or "<" in url
        or ">" in url
    ):
        return None

    host = hostname.lower().rstrip(".")
    if not host:
        return None

    netloc = host
    if ":" in host and not host.startswith("["):
        netloc = f"[{host}]"
    if port is not None and not (
        (parsed.scheme.lower() == "http" and port == 80)
        or (parsed.scheme.lower() == "https" and port == 443)
    ):
        netloc = f"{netloc}:{port}"
    canonical = urlunsplit(
        (parsed.scheme.lower(), netloc, parsed.path.rstrip("/") or "/", parsed.query, "")
    )
    return url, canonical


def is_official_source(url: str) -> bool:
    validated = _validated_url(url)
    if validated is None:
        return False
    hostname = urlsplit(url).hostname
    if hostname is None:
        return False
    host = hostname.lower().rstrip(".")
    labels = host.split(".")
    if len(labels) < 2:
        return False
    suffixes = (
        ".gov",
        ".mil",
        ".edu",
        ".govt.nz",
        ".gouv.fr",
        ".gc.ca",
        ".go.jp",
        ".gob.mx",
        ".gob.es",
        ".admin.ch",
        ".bund.de",
    )
    return (
        any(host == suffix[1:] or host.endswith(suffix) for suffix in suffixes)
        or (len(labels[-1]) == 2 and labels[-2] == "gov")
        or (len(labels[-1]) == 2 and labels[-2] == "ac")
    )


def normalize_tavily_results(
    response: object,
    *,
    max_sources: int = MAX_DISPLAYED_SOURCES,
) -> tuple[WebSource, ...]:
    if not isinstance(response, dict):
        return ()
    raw_results = response.get("results")
    if not isinstance(raw_results, list):
        return ()

    sources: list[WebSource] = []
    seen_urls: set[str] = set()
    for result in raw_results:
        if not isinstance(result, dict):
            continue
        title = result.get("title")
        content = result.get("content")
        validated_url = _validated_url(result.get("url"))
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(content, str)
            or not content.strip()
            or validated_url is None
        ):
            continue
        original_url, canonical_url = validated_url
        if canonical_url in seen_urls:
            continue
        seen_urls.add(canonical_url)
        sources.append(
            WebSource(
                title=" ".join(title.split()),
                url=original_url,
                content=" ".join(content.split()),
            )
        )

    sources.sort(key=lambda source: not is_official_source(source.url))
    return tuple(sources[:max_sources])


def search_tavily(query: str, api_key: str) -> TavilySearchOutcome:
    client = TavilyClient(api_key=api_key)
    topic = "news" if _NEWS_CUE.search(query) else "general"
    response = client.search(
        query=query,
        topic=topic,
        search_depth="basic",
        max_results=MAX_SEARCH_RESULTS,
        include_answer=False,
    )
    return TavilySearchOutcome(sources=normalize_tavily_results(response))


def search_for_turn(
    query: str,
    api_key: str,
    turn_id: str,
    cache: dict[str, TavilySearchOutcome],
) -> TavilySearchOutcome:
    cached = cache.get(turn_id)
    if cached is not None:
        return cached

    try:
        outcome = search_tavily(query, api_key)
    except Exception:
        outcome = TavilySearchOutcome(sources=(), failed=True)

    cache[turn_id] = outcome
    while len(cache) > MAX_CACHED_SEARCHES:
        del cache[next(iter(cache))]
    return outcome


def build_search_evidence(sources: tuple[WebSource, ...]) -> str:
    return "\n\n".join(
        f"Source {index}: {source.title}\n{source.content}"
        for index, source in enumerate(sources, start=1)
    )


def sanitize_web_answer(answer: str) -> str:
    answer = _MARKDOWN_LINK_PATTERN.sub(r"\1", answer)
    answer = _REFERENCE_LINK_PATTERN.sub(r"\1", answer)
    answer = _REFERENCE_DEFINITION_PATTERN.sub("", answer)
    answer = _URL_PATTERN.sub("", answer)
    answer = _CITATION_PATTERN.sub("", answer)
    return answer.strip()


def render_source_links(sources: object) -> None:
    if not isinstance(sources, list):
        return
    valid_sources = [
        source
        for source in sources[:MAX_DISPLAYED_SOURCES]
        if isinstance(source, dict)
        and isinstance(source.get("title"), str)
        and isinstance(source.get("url"), str)
        and _validated_url(source["url"]) is not None
    ]
    if not valid_sources:
        return
    st.markdown("**Sources**")
    for source in valid_sources:
        title = source.get("title")
        url = source.get("url")
        safe_title = _MARKDOWN_SPECIALS.sub(r"\\\1", title)
        st.markdown(f"[{safe_title}](<{url}>)")
