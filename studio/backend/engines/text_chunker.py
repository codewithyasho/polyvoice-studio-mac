"""Smart multilingual text chunker for long-form TTS scripts (English, Hindi, Marathi)."""

from __future__ import annotations

import re

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।\.!\?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:\—\-])\s+")


def split_text_for_tts(text: str, max_chars: int = 220) -> list[tuple[str, int]]:
    """Split long text into natural chunks <= max_chars.

    Returns a list of (chunk_text, pause_after_ms) tuples so paragraph breaks
    get slightly longer pauses than intra-paragraph sentences.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n+", cleaned) if p.strip()]
    results: list[tuple[str, int]] = []

    for p_idx, para in enumerate(paragraphs):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        para_chunks: list[str] = []
        current = ""

        def _flush_current() -> None:
            nonlocal current
            if current.strip():
                para_chunks.append(current.strip())
                current = ""

        for sent in sentences:
            if len(sent) <= max_chars:
                if not current:
                    current = sent
                elif len(current) + 1 + len(sent) <= max_chars:
                    current = f"{current} {sent}"
                else:
                    _flush_current()
                    current = sent
            else:
                _flush_current()
                # Split overly long sentences by clauses, then words
                clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c.strip()]
                buf = ""
                for clause in clauses:
                    if len(clause) <= max_chars:
                        if not buf:
                            buf = clause
                        elif len(buf) + 1 + len(clause) <= max_chars:
                            buf = f"{buf} {clause}"
                        else:
                            para_chunks.append(buf.strip())
                            buf = clause
                    else:
                        if buf:
                            para_chunks.append(buf.strip())
                            buf = ""
                        words = clause.split()
                        wbuf = ""
                        for w in words:
                            if not wbuf:
                                wbuf = w
                            elif len(wbuf) + 1 + len(w) <= max_chars:
                                wbuf = f"{wbuf} {w}"
                            else:
                                para_chunks.append(wbuf.strip())
                                wbuf = w
                        if wbuf:
                            para_chunks.append(wbuf.strip())
                if buf:
                    para_chunks.append(buf.strip())

        _flush_current()

        for c_idx, chunk in enumerate(para_chunks):
            is_last_in_para = c_idx == len(para_chunks) - 1
            is_last_para = p_idx == len(paragraphs) - 1
            if is_last_in_para and is_last_para:
                pause_ms = 0
            elif is_last_in_para:
                pause_ms = 320
            else:
                pause_ms = 160
            results.append((chunk, pause_ms))

    return results
