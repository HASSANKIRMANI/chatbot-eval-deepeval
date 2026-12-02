"""Tiny keyword retriever over the clinic knowledge base.

Deliberately simple (no embeddings) so the project runs anywhere and the
retrieval step can be unit-tested offline without an API key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

KB_PATH = Path(__file__).with_name("knowledge_base.md")

STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "if", "in",
    "is", "it", "my", "of", "on", "or", "the", "to", "what", "when", "where",
    "which", "who", "with", "you", "your", "me", "be", "at", "get", "much",
}


@dataclass(frozen=True)
class Section:
    title: str
    text: str


def load_sections(path: Path = KB_PATH) -> list[Section]:
    """Split the markdown knowledge base into '## ' sections."""
    sections: list[Section] = []
    title, lines = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if title:
                sections.append(Section(title, " ".join(lines).strip()))
            title, lines = line[3:].strip(), []
        elif title and line.strip():
            lines.append(line.strip())
    if title:
        sections.append(Section(title, " ".join(lines).strip()))
    return sections


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # crude stemming: compare the first 6 letters, so "cancel", "cancelling" and
    # "cancellations" all match. (A suffix-only rule missed this - caught by
    # test_top_result_is_the_right_section.)
    return {w[:6] for w in words if w not in STOPWORDS and len(w) > 2}


def retrieve(question: str, k: int = 2, sections: list[Section] | None = None) -> list[str]:
    """Return the text of the k sections that share the most words with the question."""
    sections = sections or load_sections()
    q = _tokens(question)
    scored = []
    for s in sections:
        score = len(q & _tokens(s.title + " " + s.text))
        score += 2 * len(q & _tokens(s.title))  # title matches count extra
        if score:
            scored.append((score, s))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [f"{s.title}: {s.text}" for _, s in scored[:k]]
