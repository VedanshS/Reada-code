"""
text_processor.py – Load, clean, and segment literary texts.

Supported formats: .txt  |  .epub  |  .pdf

Outputs
-------
TextDocument
    .sentences   : list[str]      – cleaned sentence strings
    .paragraphs  : list[list[int]]– paragraph → sentence index groups
    .raw_text    : str
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


# ── Data container ─────────────────────────────────────────────────────────────

@dataclass
class TextDocument:
    raw_text:   str
    sentences:  List[str]              = field(default_factory=list)
    paragraphs: List[List[int]]        = field(default_factory=list)  # paragraph → sent indices
    title:      str                    = "Untitled"
    source:     str                    = ""

    @property
    def n_sentences(self) -> int:
        return len(self.sentences)

    @property
    def n_paragraphs(self) -> int:
        return len(self.paragraphs)

    @property
    def n_words(self) -> int:
        return sum(len(s.split()) for s in self.sentences)

    def __repr__(self) -> str:
        return (f"<TextDocument '{self.title}' "
                f"| {self.n_sentences} sentences, {self.n_paragraphs} paragraphs, "
                f"{self.n_words} words>")


# ── Loaders ────────────────────────────────────────────────────────────────────

def _load_txt(path: Path) -> str:
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def _load_pdf(path: Path) -> str:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("Install PyMuPDF: pip install PyMuPDF")
    doc  = fitz.open(str(path))
    text = "\n\n".join(page.get_text() for page in doc)
    doc.close()
    return text


def _load_epub(path: Path) -> str:
    try:
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("Install ebooklib + bs4: pip install ebooklib beautifulsoup4")
    book   = epub.read_epub(str(path))
    chunks = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        chunks.append(soup.get_text(separator="\n"))
    return "\n\n".join(chunks)


_LOADERS = {".txt": _load_txt, ".pdf": _load_pdf, ".epub": _load_epub}


# ── Cleaning ───────────────────────────────────────────────────────────────────

_HEADER_RE   = re.compile(r'^(chapter|part|section|book)\s+[\divxlc]+', re.I | re.M)
_WHITESPACE  = re.compile(r'[ \t]+')
_BLANK_LINES = re.compile(r'\n{3,}')


def _clean(text: str) -> str:
    # Strip Project Gutenberg boilerplate
    markers = [
        r'\*\*\*\s*START OF.*?\*\*\*',
        r'\*\*\*\s*END OF.*?\*\*\*',
    ]
    for m in markers:
        text = re.sub(m, '', text, flags=re.S | re.I)

    text = _HEADER_RE.sub('', text)          # remove chapter headings
    text = _WHITESPACE.sub(' ', text)         # normalise spaces
    text = _BLANK_LINES.sub('\n\n', text)     # normalise paragraph breaks
    return text.strip()


# ── Sentence segmentation ──────────────────────────────────────────────────────

_SENT_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z"])')

def _split_sentences(text: str) -> List[str]:
    """
    Heuristic sentence splitter (no NLP dependency at this stage).
    Falls back gracefully; SpaCy will be used for NER later anyway.
    """
    try:
        import spacy
        from config import SPACY_MODEL
        nlp = spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])
        nlp.max_length = 3_000_000
        sentences = []
        # Process in chunks to avoid memory issues with long books
        chunk_size = 50_000
        for start in range(0, len(text), chunk_size):
            chunk = text[start : start + chunk_size]
            doc   = nlp(chunk)
            sentences.extend([s.text.strip() for s in doc.sents if s.text.strip()])
        return sentences
    except Exception as exc:
        logger.warning(f"SpaCy sentence split failed ({exc}), using regex fallback.")
        raw = _SENT_END.split(text)
        return [s.strip() for s in raw if s.strip()]


# ── Paragraph grouping ─────────────────────────────────────────────────────────

def _group_paragraphs(raw_text: str, sentences: List[str]) -> List[List[int]]:
    """
    Align paragraphs (separated by blank lines) to sentence indices.
    Returns list-of-lists: each inner list is the sentence indices in that paragraph.
    """
    raw_paragraphs = [p.strip() for p in raw_text.split('\n\n') if p.strip()]

    # Build a flat sentence lookup
    sent_set = set(sentences)
    paragraphs: List[List[int]] = []
    sent_idx   = 0

    for para in raw_paragraphs:
        para_sent_indices: List[int] = []
        # Collect sentences that belong to this paragraph block
        para_sents = _SENT_END.split(para)
        for ps in para_sents:
            ps = ps.strip()
            if not ps:
                continue
            # Match to nearest unmatched sentence by string overlap
            while sent_idx < len(sentences):
                if sentences[sent_idx].startswith(ps[:30]) or ps[:30] in sentences[sent_idx]:
                    para_sent_indices.append(sent_idx)
                    sent_idx += 1
                    break
                sent_idx += 1
        if para_sent_indices:
            paragraphs.append(para_sent_indices)

    # Catch any remaining sentences as a trailing paragraph
    remaining = list(range(sent_idx, len(sentences)))
    if remaining:
        paragraphs.append(remaining)

    return paragraphs


# ── Public API ─────────────────────────────────────────────────────────────────

def load_book(path: str | Path, title: str | None = None) -> TextDocument:
    """
    Load a book from *path* and return a :class:`TextDocument`.

    Parameters
    ----------
    path  : path to .txt / .pdf / .epub file
    title : optional title override (defaults to filename stem)

    Returns
    -------
    TextDocument
    """
    path   = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _LOADERS:
        raise ValueError(f"Unsupported format '{suffix}'. Use: {list(_LOADERS)}")

    logger.info(f"Loading '{path}' …")
    raw  = _LOADERS[suffix](path)
    raw  = _clean(raw)

    logger.info("Segmenting sentences …")
    sents = _split_sentences(raw)
    sents = [s for s in sents if len(s.split()) >= 3]   # drop noise

    logger.info(f"Grouping into paragraphs …")
    paras = _group_paragraphs(raw, sents)

    doc = TextDocument(
        raw_text   = raw,
        sentences  = sents,
        paragraphs = paras,
        title      = title or path.stem,
        source     = str(path),
    )
    logger.info(repr(doc))
    return doc