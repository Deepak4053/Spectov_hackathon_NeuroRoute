"""Dependency-free retrieval: markdown/text/PDF chunking + BM25.

Besides ranking chunks, `relevance()` answers the router's question
"do my documents actually cover this query?" using idf-weighted term
coverage, so general-knowledge questions do not trigger retrieval.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

STOP = set(
    """a an the of to in on for with and or but is are was were be been being do does did have has had
what which who whom whose when where why how this that these those it its i me my we our you your they
them their he she his her can could should would will shall may might must tell please give show about
from by at as into than then so if not no yes much many any some there here also just more most other
such only own same too very""".split()
)
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+")


def stem(token: str) -> str:
    """Tiny, consistent stemmer: plans/plan, charged/charges/charge, retained/retain all collapse."""
    t = token
    if t.replace(".", "").isdigit() or len(t) <= 3 or t == "https":
        return t
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("sses"):
        t = t[:-2]
    elif t.endswith("ing") and len(t) > 6:
        t = t[:-3]
    elif t.endswith("ed") and len(t) > 5:
        t = t[:-2]
    elif t.endswith("s") and not t.endswith(("ss", "us")):
        t = t[:-1]
    if len(t) > 4 and t.endswith("e"):
        t = t[:-1]
    return t


def content_terms(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [stem(t) for t in _TOKEN.findall(text) if t not in STOP]


@dataclass
class Chunk:
    id: int
    source: str
    heading: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.source} › {self.heading}" if self.heading else self.source


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float

    def to_dict(self) -> dict:
        return {
            "source": self.chunk.source,
            "heading": self.chunk.heading,
            "text": self.chunk.text,
            "score": round(self.score, 3),
            "coverage": round(self.coverage, 3),
        }


@dataclass
class Relevance:
    hits: list[Hit]
    coverage: float
    specific_terms: list[str]
    latency_s: float
    domain_terms: list[str] = field(default_factory=list)


def chunk_text(source: str, text: str, max_words: int = 110) -> list[tuple[str, str]]:
    """Split markdown/plain text into (heading_path, body) pieces."""
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    current_heading = ""

    def flush() -> None:
        if current:
            sections.append((current_heading, current.copy()))
            current.clear()

    for raw in text.splitlines():
        line = raw.strip()
        match = re.match(r"^(#{1,6})\s+(.*)$", line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_heading = " › ".join(t for _, t in stack)
        elif line:
            current.append(line)
    flush()

    pieces: list[tuple[str, str]] = []
    for heading, lines in sections:
        body = "\n".join(lines)
        words = body.split()
        if len(words) <= max_words:
            pieces.append((heading, body))
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n+", body)
        group: list[str] = []
        count = 0
        for sentence in sentences:
            s_words = sentence.split()
            if len(s_words) > max_words:
                if group:
                    pieces.append((heading, " ".join(group)))
                    group, count = [], 0
                for start in range(0, len(s_words), max_words):
                    pieces.append((heading, " ".join(s_words[start : start + max_words])))
                continue
            n = len(s_words)
            if group and count + n > max_words:
                pieces.append((heading, " ".join(group)))
                group, count = [], 0
            group.append(sentence)
            count += n
        if group:
            pieces.append((heading, " ".join(group)))
    return pieces


def document_overview(query: str) -> bool:
    """Recognize requests for an overview of the selected file or files."""
    return bool(re.search(
        r"\b(summarize|summarise|summary|overview)\b.{0,36}\b(documents?|files?|pdfs?|uploads?|this)\b"
        r"|^\s*(summarize|summarise|summary|overview)[.!?\s]*$"
        r"|\bwhat\s+(?:is|are)\s+(?:this|these|the|my)\b.{0,30}\b(documents?|files?|pdfs?)\s+about\b",
        query, re.IGNORECASE,
    ))


def requests_documents(query: str) -> bool:
    """A reference to a selected file makes the answer evidence-bound even in Auto."""
    return document_overview(query) or bool(re.search(
        r"\b(?:the|this|these|my|our|attached|uploaded|provided|selected)\s+"
        r"(?:(?:attached|uploaded|provided|selected)\s+)?(?:documents?|files?|pdfs?|uploads?)\b",
        query, re.IGNORECASE,
    ))


# A shared unit or conversational word gives little evidence of a shared subject.
_ROUTING_NOISE = set(content_terms(
    "second minute hour day week month year time monthly per between since get much many "
    "long explain compare difference briefly give answer question"
))


def read_document(name: str, data: bytes) -> str:
    if Path(name).suffix.lower() == ".pdf":
        text = read_pdf(data)
        if not text.strip():
            raise ValueError("This PDF has no readable text. Run OCR or upload a text-selectable PDF.")
    else:
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        text = data.decode(encoding)
    if not content_terms(text):
        raise ValueError("This file has no readable text.")
    return text


def read_pdf(data: bytes) -> str:
    try:
        from io import BytesIO

        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PDF support needs `pip install pypdf`") from exc
    reader = PdfReader(BytesIO(data))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {number}\n\n{text}")
    return "\n\n".join(pages)


class Retriever:
    K1 = 1.5
    B = 0.75

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._tf: list[Counter] = []
        self._len: list[int] = []
        self._df: Counter = Counter()
        self._doc_df: Counter = Counter()  # leading subject of each document title
        self._avg_len = 1.0
        self.sources: dict[str, int] = {}

    # ---- building the index -------------------------------------------------
    @classmethod
    def from_directory(cls, directory: Path | str) -> "Retriever":
        retriever = cls()
        for path in sorted(Path(directory).glob("*")):
            if path.suffix.lower() in {".md", ".txt"}:
                retriever.add_document(path.name, path.read_text(encoding="utf-8", errors="ignore"))
            elif path.suffix.lower() == ".pdf":
                try:
                    retriever.add_document(path.name, read_pdf(path.read_bytes()))
                except RuntimeError:
                    continue
        return retriever

    def add_document(self, name: str, text: str) -> int:
        added = 0
        for heading, body in chunk_text(name, text):
            self.chunks.append(Chunk(len(self.chunks), name, heading, body))
            added += 1
        self.sources[name] = self.sources.get(name, 0) + added
        self._reindex()
        return added

    def _reindex(self) -> None:
        self._tf, self._len, self._df, self._doc_df = [], [], Counter(), Counter()
        titles: dict[str, set[str]] = {}
        for chunk in self.chunks:
            terms = content_terms(f"{chunk.heading} {chunk.text}")
            counts = Counter(terms)
            self._tf.append(counts)
            self._len.append(max(len(terms), 1))
            self._df.update(counts.keys())
            title = content_terms(chunk.heading.split(" › ")[0])
            titles.setdefault(chunk.source, set()).update(title[:1])
        for title_terms in titles.values():  # document-title vocabulary (e.g. the product name)
            self._doc_df.update(title_terms)
        self._avg_len = (sum(self._len) / len(self._len)) if self._len else 1.0

    # ---- scoring --------------------------------------------------------------
    def _idf(self, term: str) -> float:
        n, df = len(self.chunks), self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _bm25(self, q_terms: set[str], i: int) -> float:
        tf, length, score = self._tf[i], self._len[i], 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if f:
                denom = f + self.K1 * (1 - self.B + self.B * length / self._avg_len)
                score += self._idf(term) * f * (self.K1 + 1) / denom
        return score

    def _coverage(self, q_terms: list[str], i: int) -> float:
        # Numbers that appear nowhere in the corpus (e.g. "130,000" in a word problem) are
        # values, not vocabulary - they must not dilute the score.
        terms = [t for t in q_terms if not (t.replace(".", "").isdigit() and self._df.get(t, 0) == 0)]
        if not terms:
            return 0.0
        total = sum(self._idf(t) for t in terms)
        matched = sum(self._idf(t) for t in terms if t in self._tf[i])
        return matched / total if total else 0.0

    def domain_terms(self, q_terms: list[str]) -> list[str]:
        """A recurring leading title word can identify the subject even when the answer is missing."""
        n_docs = len(self.sources)
        if n_docs < 2:
            return []
        anchors = [t for t in q_terms if self._doc_df.get(t, 0) >= 0.8 * n_docs and len(t) > 3]
        other_topics = set(q_terms).difference(anchors, _ROUTING_NOISE)
        if other_topics and not other_topics.intersection(self._df):
            return []
        return anchors

    def may_cover(self, query: str, terms: list[str]) -> bool:
        """Cheap vocabulary check before ranking passages in Auto mode."""
        if self.domain_terms(terms):
            return True
        topics = {t for t in terms if t.isalpha() and t not in _ROUTING_NOISE}
        matched = topics.intersection(self._df)
        if not matched:
            return False
        definition = re.fullmatch(r"\s*what(?: is|'s) an? ([\w -]+)[?!.]*\s*", query, re.I)
        if definition:
            # A passing mention (e.g. "no credit card required") cannot define a term.
            subject = re.escape(definition[1].strip())
            defines = re.compile(rf"(?:^|[.!?]\s+)(?:(?:a|an|the)\s+)?{subject}\s+(?:is|means|refers to)\b", re.I | re.M)
            return any(defines.search(c.text) for c in self.chunks)
        comparison = re.search(r"\b(?:compare|difference between) (.+?) (?:and|with) (.+?)[?.!]*$", query, re.I)
        if comparison:
            left, right = (set(content_terms(side)) - _ROUTING_NOISE for side in comparison.groups())
            if not ((left - right) & matched and (right - left) & matched):
                return False
        return len(matched) >= 2 or matched == topics

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not self.chunks:
            return []
        q_terms = list(dict.fromkeys(content_terms(query)))
        scored = [(self._bm25(set(q_terms), i), i) for i in range(len(self.chunks))]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(reverse=True)
        return [Hit(self.chunks[i], score, self._coverage(q_terms, i)) for score, i in scored[:k]]

    def document_hits(self, query: str, k: int = 3) -> list[Hit]:
        if not document_overview(query):
            return self.search(query, k)
        # Start a file overview with one excerpt from each selected source.
        first_chunks: dict[str, Chunk] = {}
        for chunk in self.chunks:
            first_chunks.setdefault(chunk.source, chunk)
            if len(first_chunks) >= k:
                break
        return [Hit(chunk, 0.0, 0.0) for chunk in first_chunks.values()]

    def relevance(self, query: str, k: int = 3, *, document_only: bool = False) -> Relevance:
        """Search + judge whether the docs genuinely cover the query."""
        start = time.perf_counter()
        q_terms = list(dict.fromkeys(content_terms(query)))
        if not document_only and not self.may_cover(query, q_terms):
            return Relevance([], 0.0, [], time.perf_counter() - start)
        hits = self.document_hits(query, k) if document_only else self.search(query, k)
        specific: list[str] = []
        if hits and q_terms:
            idf_max = self._idf("\x00unseen")
            top = hits[0].chunk.id
            specific = [
                t for t in q_terms if t in self._tf[top] and t not in _ROUTING_NOISE
                and (len(self.chunks) == 1 or self._idf(t) >= 0.35 * idf_max)
            ]
        coverage = hits[0].coverage if hits else 0.0
        return Relevance(hits, coverage, specific, time.perf_counter() - start, self.domain_terms(q_terms))
