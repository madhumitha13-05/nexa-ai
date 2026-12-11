import re
import unicodedata
from dataclasses import dataclass

KNOWLEDGE_BASE_ROUTE = "Knowledge Base"
GROQ_AI_ROUTE = "Groq AI"

_QUESTION_PATTERN = re.compile(r"^Q:\s*(.+?)\s*$")
_SECTION_PATTERN = re.compile(r"^\d+\.\s+[A-Z][A-Z0-9 &/-]*$")
_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "been",
        "being",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "should",
        "that",
        "the",
        "then",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)
_TOKEN_ALIASES = {
    "arent": "not",
    "cant": "cannot",
    "coding": "code",
    "computers": "computer",
    "debited": "debit",
    "debits": "debit",
    "failed": "fail",
    "fails": "fail",
    "failure": "fail",
    "freezes": "freeze",
    "frozen": "freeze",
    "freezing": "freeze",
    "doesnt": "not",
    "dont": "not",
    "didnt": "not",
    "isnt": "not",
    "links": "link",
    "phones": "phone",
    "payments": "payment",
    "sluggish": "slow",
    "slowly": "slow",
    "stuck": "pending",
    "wifi": "wifi",
    "wasnt": "not",
    "working": "work",
    "works": "work",
}
_BROAD_TOPIC_TERMS = frozenset(
    {
        "account",
        "app",
        "bank",
        "bluetooth",
        "browser",
        "code",
        "computer",
        "document",
        "email",
        "form",
        "internet",
        "link",
        "mobile",
        "password",
        "payment",
        "pdf",
        "phone",
        "refund",
        "resume",
        "student",
        "upi",
        "website",
        "wifi",
    }
)


@dataclass(frozen=True)
class FAQEntry:
    question: str
    answer: str


def parse_faq_entries(text: str) -> tuple[FAQEntry, ...]:
    entries: list[FAQEntry] = []
    current_question: str | None = None
    answer_lines: list[str] = []
    collecting_answer = False

    def finish_entry() -> None:
        if current_question is None or not collecting_answer:
            return
        answer = "\n".join(answer_lines).strip()
        if answer:
            entries.append(FAQEntry(question=current_question, answer=answer))

    for line in text.splitlines():
        question_match = _QUESTION_PATTERN.match(line)
        if question_match:
            finish_entry()
            current_question = question_match.group(1).strip()
            answer_lines = []
            collecting_answer = False
        elif current_question is not None and line.strip() == "A:":
            collecting_answer = True
        elif collecting_answer and (
            line.strip() == "OFFICIAL AND REFERENCE SOURCES"
            or _SECTION_PATTERN.match(line.strip())
        ):
            finish_entry()
            current_question = None
            answer_lines = []
            collecting_answer = False
        elif collecting_answer:
            answer_lines.append(line.rstrip())

    finish_entry()
    return tuple(entries)


def _keywords(text: str) -> frozenset[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = normalized.replace("’", "'")
    normalized = re.sub(r"(?<=[a-z])'(?=[a-z])", "", normalized)
    normalized = re.sub(r"\bwi[\s-]+fi\b", "wifi", normalized)
    return frozenset(
        _TOKEN_ALIASES.get(token, token)
        for token in _TOKEN_PATTERN.findall(normalized)
        if token not in _STOPWORDS
    )


def match_faq(
    question: str,
    entries: tuple[FAQEntry, ...],
) -> FAQEntry | None:
    query_terms = _keywords(question)
    if not query_terms:
        return None

    candidates: list[tuple[float, FAQEntry]] = []
    for entry in entries:
        question_terms = _keywords(entry.question)
        if query_terms == question_terms:
            candidates.append((1.0, entry))
            continue
        if len(query_terms) < 2:
            continue

        question_matches = query_terms & question_terms
        if len(question_matches) < 2:
            continue
        if not question_matches.difference(_BROAD_TOPIC_TERMS):
            continue

        answer_terms = _keywords(entry.answer)
        answer_only_matches = query_terms & (answer_terms - question_terms)
        weighted_coverage = (
            len(question_matches) + 0.35 * len(answer_only_matches)
        ) / len(query_terms)
        question_precision = len(question_matches) / len(question_terms)
        score = 0.8 * weighted_coverage + 0.2 * question_precision
        if weighted_coverage >= 0.65 and score >= 0.72:
            candidates.append((score, entry))

    if not candidates:
        return None

    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.12:
        return None
    return candidates[0][1]
