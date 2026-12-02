"""Deterministic text handling: normalization, tokens, value comparison, identifiers.

Three normal forms are kept strictly apart:

``norm``       comparison form of free text (case, accents and punctuation removed)
``match_key``  lookup key for node names and aliases (``norm`` plus umlaut digraphs)
``norm_value`` comparison form of statement values (``norm`` plus number words)

Content may be in any language. ``norm`` keeps the letters and digits of every
script; what it does to Latin text is frozen, because existing databases hold
keys in exactly that form.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from datetime import date, datetime
from functools import lru_cache
from typing import Literal

_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_ID_SAFE = re.compile(r"[^a-z0-9]+")
_PLAIN = frozenset("0123456789abcdefghijklmnopqrstuvwxyz")
#: Up to here lie the Latin blocks and the marks that combine with Latin letters.
_FIRST_OTHER_SCRIPT = 0x0370
#: A sign that Latin text uses and that casefolds into a Greek letter. It never counted in a key.
_MICRO_SIGN = "\u00b5"
ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")

STOPWORDS: frozenset[str] = frozenset(
    """
    der die das den dem des ein eine einen einem einer eines und oder aber auch nicht kein keine ist sind war
    wird werden wie was wer wo welche welcher welches wir ich du ihr sie es man im in an am auf aus bei mit nach
    von vom zu zum zur fuer fur ueber uber unter vor durch gegen ohne um bis als dass ob wenn dann noch nur schon
    mal nochmal bitte eigentlich denn doch so sich mir mich dir dich uns euch hat haben hatte kann koennen konnen
    soll sollen muss muessen mussen darf duerfen durfen will wollen mache mach machen einmal gibt
    the a an and or but also not no none is are was were be been being how what who where when why which we i you
    they it in on at to of for with by from about into through over under before after between out off up down as
    that if then still just already please actually so me my your our their has have had can could shall should
    must may might will would do does did make made get got this these those there here
    """.split()
)

_NUMBER_WORDS = {
    "null": "0", "kein": "0", "keine": "0", "keinen": "0", "zero": "0", "no": "0", "none": "0",
    "ein": "1", "eine": "1", "einen": "1", "einer": "1", "eins": "1", "one": "1",
    "zwei": "2", "two": "2", "drei": "3", "three": "3", "vier": "4", "four": "4",
    "fuenf": "5", "funf": "5", "five": "5", "sechs": "6", "six": "6", "sieben": "7", "seven": "7",
    "acht": "8", "eight": "8", "neun": "9", "nine": "9", "zehn": "10", "ten": "10",
    "elf": "11", "eleven": "11", "zwoelf": "12", "zwolf": "12", "twelve": "12",
}  # fmt: skip

ValueRelation = Literal["equal", "unclear", "different"]


def norm(text: object) -> str:
    """Lower-case, strip accents and punctuation, collapse whitespace.

    Letters and digits of every script count. Of the Latin script only what reduces
    to ``a-z`` does: ``é`` is ``e``, but ``ø`` and ``ł`` separate words like punctuation.
    That is not what one would choose today; it is the form of the keys in every
    existing database, and changing it would orphan them.
    """
    raw = str(text or "")
    if raw.isascii():
        return _NON_ALNUM.sub(" ", raw.lower()).strip()
    decomposed = unicodedata.normalize("NFKD", raw.replace(_MICRO_SIGN, " ").casefold())
    kept: list[str] = []
    in_word = False  # the last character kept is a letter of another script, or a mark on one
    for ch in decomposed:
        role, alone = _role(ch)
        if role == "mark":
            kept.append(ch if in_word else alone)
        else:
            kept.append(alone)
            in_word = role == "word"
    return unicodedata.normalize("NFC", " ".join("".join(kept).split()))


@lru_cache(maxsize=16384)
def _role(ch: str) -> tuple[str, str]:
    """How one character of folded text enters a key: its role, and what it contributes on its own.

    ``plain``  a-z, 0-9, and the decimal digits of any script as 0-9
    ``word``   a letter of a script other than Latin
    ``mark``   an accent or vowel sign: part of a word of another script (か and が are two
               letters), nothing after a Latin letter (é is e)
    ``gap``    everything else: it separates words
    """
    if ch in _PLAIN:
        return "plain", ch
    category = unicodedata.category(ch)
    if category[0] == "M":
        return "mark", "" if unicodedata.combining(ch) else " "
    if ord(ch) >= _FIRST_OTHER_SCRIPT and not unicodedata.name(ch, "").startswith("LATIN"):
        if category == "Nd":
            return "plain", str(unicodedata.decimal(ch))
        if category[0] == "L" or category == "Nl":
            return "word", ch
    return "gap", " "


@lru_cache(maxsize=4096)
def name_key(name: str) -> str:
    """``norm`` of an aspect or view name.

    A few names stand on every statement and are compared on every prompt, so each
    is normalized once.
    """
    return norm(name)


def tokens(text: object) -> list[str]:
    normalized = norm(text)
    return normalized.split() if normalized else []


def content_tokens(text: object, *, min_length: int = 2) -> list[str]:
    """Tokens that carry meaning: no stop words, no single characters."""
    return [t for t in tokens(text) if len(t) >= min_length and t not in STOPWORDS]


def match_key(text: object) -> str:
    """Lookup key for names and aliases.

    ``Müller``, ``Mueller`` and ``Muller`` share one key, because German text is
    often typed without umlauts. The fold is applied to both sides of every
    comparison, so it never has to be linguistically correct.
    """
    return " ".join(_fold_digraphs(t) for t in tokens(text))


def _fold_digraphs(token: str) -> str:
    return token.replace("ae", "a").replace("oe", "o").replace("ue", "u")


def norm_value(text: object) -> str:
    """Comparison form of a statement value. The raw value is what gets stored."""
    return " ".join(_NUMBER_WORDS.get(t, t) for t in tokens(text))


def compare_values(a: str, b: str) -> ValueRelation:
    """Compare two normalized values.

    ``unclear`` means one token set is contained in the other ("PostgreSQL" vs
    "PostgreSQL 16"): the deterministic path cannot tell a refinement from a
    change, so the checker decides.
    """
    if a == b:
        return "equal"
    set_a, set_b = set(a.split()), set(b.split())
    if set_a and set_b and (set_a <= set_b or set_b <= set_a):
        return "unclear"
    return "different"


def slugify(text: object, *, fallback_prefix: str = "node") -> str:
    """Turn any name into a valid, stable id (``^[a-z][a-z0-9_-]{0,63}$``)."""
    slug = _ID_SAFE.sub("-", norm(text)).strip("-")
    if not slug:
        digest = hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:8]
        return f"{fallback_prefix}-{digest}"
    if not slug[0].isalpha():
        slug = f"n-{slug}"
    return slug[:64].rstrip("-")


def is_valid_id(candidate: object) -> bool:
    return isinstance(candidate, str) and bool(ID_PATTERN.match(candidate))


# --- typed values ------------------------------------------------------------

_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_GERMAN_DATE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
_SLASH_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")


def number_key(value: str) -> str | None:
    """Canonical form of a numeric value incl. its unit words, or None if there is no number."""
    spelled = " ".join(_NUMBER_WORDS.get(t, t) for t in str(value or "").casefold().split())
    match = _NUMBER.search(spelled)
    if not match:
        return None
    number = float(match.group(0).replace(",", "."))
    rendered = str(int(number)) if number.is_integer() else repr(number)
    unit = norm(spelled[: match.start()] + " " + spelled[match.end() :])
    return f"{rendered} {unit}".strip()


def date_key(value: str) -> str | None:
    """ISO form of the first date in the value, or None."""
    text = str(value or "")
    for pattern, order in ((_ISO_DATE, (0, 1, 2)), (_GERMAN_DATE, (2, 1, 0)), (_SLASH_DATE, (2, 0, 1))):
        match = pattern.search(text)
        if not match:
            continue
        parts = [int(match.group(i + 1)) for i in range(3)]
        year, month, day = (parts[i] for i in order)
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            continue
    return None


def typed_value_key(value: str, value_type: str) -> str:
    """Comparison key of a value under its declared type; falls back to ``norm_value``."""
    if value_type == "number":
        return number_key(value) or norm_value(value)
    if value_type == "date":
        return date_key(value) or norm_value(value)
    return norm_value(value)


# --- identifiers in free text -------------------------------------------------

_GENERIC_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9_])([A-Z]{2,6}-\d{2,6}|[A-Z]-\d{2,5})(?![A-Za-z0-9_])")
_TECHNICAL_IDENTIFIER = re.compile(
    r"^(?:SHA|MD|UTF|ISO|AES|RSA|BASE|RFC|TLS|SSL|HTTP|IEEE|ECMA|CVE|UTC|GMT|CP|EN|DIN|PEP|ES|CSS|HTML|X)-\d",
)


def generic_identifiers(text: str) -> list[str]:
    """Ticket-like identifiers (``ADR-0040``, ``CMX-12``) in order of first appearance.

    Well-known technical names of the same shape (``SHA-256``, ``UTF-16`` ...)
    are not project identifiers and are left out.
    """
    seen: dict[str, None] = {}
    for match in _GENERIC_IDENTIFIER.finditer(text or ""):
        candidate = match.group(1)
        if not _TECHNICAL_IDENTIFIER.match(candidate):
            seen.setdefault(candidate)
    return list(seen)


# --- full-text queries --------------------------------------------------------

_QUERY_SPLIT = re.compile(r"[\s,;:!?()\[\]{}\"'`<>|=*]+")
_COMPOUND = re.compile(r"[-_./]")


#: A pasted log or diff must not turn into a query with thousands of terms.
MAX_QUERY_TERMS = 48


def fts_terms(text: str, extra: Iterable[str] = ()) -> list[str]:
    """Search terms of a prompt in FTS5 form.

    Compound identifiers (``E-4711``, ``max_retry``, ``S2.1A``) become quoted
    phrases so their parts must be adjacent; every content word is added on its
    own. Terms are deduplicated in order; only the first ``MAX_QUERY_TERMS`` count.
    """
    out: dict[str, None] = {}
    for raw in _QUERY_SPLIT.split(text or ""):
        if len(out) >= MAX_QUERY_TERMS:
            break
        word = raw.strip(".-_/")
        if not word:
            continue
        parts = tokens(word)
        if len(parts) > 1 and _COMPOUND.search(word):
            out.setdefault('"' + " ".join(parts) + '"')
        for part in parts:
            if len(part) >= 2 and part not in STOPWORDS:
                out.setdefault(f'"{part}"')
    for term in extra:
        parts = tokens(term)
        if parts:
            out.setdefault('"' + " ".join(parts) + '"')
    return list(out)


def fts_query(text: str, extra: Iterable[str] = ()) -> str:
    """The FTS5 MATCH expression for a prompt, or '' if nothing is searchable."""
    return " OR ".join(fts_terms(text, extra))


# --- misc -----------------------------------------------------------------------


def as_text(value: object) -> str:
    """Coerce any JSON value an LLM may return where a string was asked for."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {as_text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return "; ".join(part for part in (as_text(v) for v in value) if part)
    return str(value).strip()


def shorten(text: str, limit: int) -> str:
    """Cut at a word boundary and mark the cut."""
    flat = " ".join((text or "").split())
    if len(flat) <= limit:
        return flat
    cut = flat[: max(1, limit - 1)]
    head = cut.rsplit(" ", 1)[0] if " " in cut[limit // 2 :] else cut
    return head.rstrip(" ,;:.") + "…"


def parse_time(value: object) -> float | None:
    """Unix seconds from a number or an ISO date/time string."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").timestamp()
    except ValueError:
        return None
