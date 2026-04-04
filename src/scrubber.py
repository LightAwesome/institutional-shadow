# src/scrubber.py
"""PII detection at display time — does NOT modify stored vectors."""
import spacy

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def detect_pii(text: str) -> list[dict]:
    """Detect person names in text."""
    doc = _get_nlp()(text)
    return [
        {
            "text": ent.text,
            "label": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char,
        }
        for ent in doc.ents
        if ent.label_ == "PERSON"
    ]


def redact_text(text: str) -> str:
    """Replace person names with [PERSON] tag."""
    doc = _get_nlp()(text)
    result = text
    for ent in reversed(doc.ents):
        if ent.label_ == "PERSON":
            result = result[: ent.start_char] + "[PERSON]" + result[ent.end_char :]
    return result


def has_pii(text: str) -> bool:
    """Quick check: does this text contain person names?"""
    return len(detect_pii(text)) > 0
