"""Shared programming-language detection utilities across TaskEncoder, Linter, Verifiers, and LLM Client."""

import re
from typing import Optional, Tuple


# Ordered to avoid substring collisions (e.g. JavaScript before Java, TypeScript, C++ before C)
LANGUAGE_PATTERNS: Tuple[Tuple[str, str, str, re.Pattern], ...] = (
    ("javascript", "JavaScript", "javascript", re.compile(r"\b(?:javascript|node\.?js|ecmascript)\b", re.I)),
    ("typescript", "TypeScript", "typescript", re.compile(r"\btypescript\b", re.I)),
    ("java", "Java", "java", re.compile(r"\bjava\b", re.I)),
    ("cpp", "C++", "cpp", re.compile(r"(?:^|\W)c\+\+(?:\W|$)", re.I)),
    ("csharp", "C#", "csharp", re.compile(r"(?:^|\W)c#(?:\W|$)|\bcsharp\b", re.I)),
    ("python", "Python", "python", re.compile(r"\bpython\b", re.I)),
    ("rust", "Rust", "rust", re.compile(r"\brust\b", re.I)),
    ("go", "Go", "go", re.compile(r"\b(?:golang|in\s+go)\b", re.I)),
    ("sql", "SQL", "sql", re.compile(r"\bsql\b", re.I)),
)

GENERIC_CODE_RE = re.compile(
    r"\b(function|method|class|program|algorithm|leetcode|code|coding|debug|refactor|sort|array|tree|graph|regex|script|palindrome|factorial|fibonacci|binary\s+search|o\(n\)|complexity|compile)\b",
    re.I,
)


def detect_programming_language(text: str) -> Optional[Tuple[str, str, str]]:
    """Return (lang_id, display_name, markdown_fence) if an explicit language is requested, else None."""
    for lang_id, display_name, fence, pattern in LANGUAGE_PATTERNS:
        if pattern.search(text):
            return lang_id, display_name, fence
    return None


def is_code_task(text: str) -> bool:
    """Return True if text describes a programming / software task."""
    return detect_programming_language(text) is not None or bool(GENERIC_CODE_RE.search(text))
