"""Entity extraction for HyperNepaliRAG.

The hypergraph is only as good as its entities: every hyperedge (passage)
connects the entities found in it, and multi-hop expansion follows those
connections. This module finds entities in Nepali and English text.

Three extractors, chosen with settings.entity_extractor:

    "gazetteer"  (default) dictionary lookup with Nepali-aware boundaries.
                 Fast, deterministic, works offline. Recall is limited to the
                 names in data/gazetteer/nepali_entities.json, plus a small
                 pattern rule for "<name> नदी/ताल/हिमाल/..." phrases.
    "llm"        asks the Ollama model to list named entities (JSON). Finds
                 names that are not in the gazetteer; results are cached on
                 disk so each passage is sent once.
    "hybrid"     union of both.

Why a Nepali-aware matcher? Nepali attaches case markers directly to the
noun: काठमाडौंमा, पोखराको, सगरमाथाले. A plain substring search would also
match inside unrelated words (भोजपुर inside भोजपुरी). We accept a match only
when it starts at a word boundary and ends at a word boundary or at one of
the known suffixes.

English aliases (Kathmandu → काठमाडौं) are mapped to the same canonical
node, so an English question can reach Nepali passages through the graph.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Set, Tuple

from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

DEVANAGARI = "\u0900-\u097F"

# Postpositions and plural markers that attach to Nepali nouns.
# Up to two can follow an entity (e.g. "जिल्लाहरूमा").
NEPALI_SUFFIXES = [
    "हरूको", "हरूका", "हरूकी", "हरूमा", "हरूले", "हरूलाई", "हरूबाट",
    "हरू", "हरु",
    "भन्दा", "देखि", "सम्म", "बाटै", "बाट", "लाई", "द्वारा", "भित्र",
    "सँगै", "सँग", "संग", "तिर", "पछि", "अघि", "माथि", "मुनि", "नजिक",
    "को", "का", "की", "कै", "मा", "मै", "ले", "नै",
]
_SUFFIX_RE = "(?:" + "|".join(sorted(map(re.escape, NEPALI_SUFFIXES), key=len, reverse=True)) + ")"

# Head words used by the pattern rule: "<X> नदी" → entity "X नदी".
PATTERN_HEADS = [
    "राष्ट्रिय निकुञ्ज", "दरबार क्षेत्र", "नदी", "ताल", "हिमाल", "जात्रा",
    "मन्दिर", "पर्व", "आयोग", "गाउँपालिका", "नगरपालिका",
]
# Words that commonly precede those heads but are not names.
PATTERN_STOP = {
    "यो", "त्यो", "यस", "उक्त", "सो", "कुन", "कुनै", "प्रमुख", "मुख्य", "ठूलो",
    "सबैभन्दा", "पवित्र", "अग्लो", "गहिरो", "लामो", "सानो", "पहिलो", "दोस्रो",
    "अन्य", "धेरै", "विभिन्न", "सहायक", "हिमाली", "पहाडी", "राष्ट्रिय", "प्रसिद्ध",
    "सात", "आठ", "तीन", "चार", "दुई", "एक", "नयाँ", "पुरानो", "हरेक", "प्रत्येक",
    "को", "मा", "र", "वा", "तथा", "हो", "छ", "छन्", "थियो", "भएको", "रहेको",
    "यी", "ती", "वटा", "जना", "अरू", "सबै", "केही", "धेरैजसो", "विश्वकै",
}
_PATTERN_BAD_ENDINGS = ("को", "का", "की", "मा", "ले", "ने", "हरू", "हरु", "जसो", "ै", "वटा", "एको", "िएको")


# ── Text normalisation ────────────────────────────────────────────────────────

_ZW = dict.fromkeys(map(ord, "\u200c\u200d\ufeff"), None)


def normalize(text: str) -> str:
    """NFC, drop zero-width joiners, treat chandrabindu like anusvara.

    काठमाडौँ and काठमाडौं are both common spellings; mapping ँ → ं makes
    them match without listing both everywhere.
    """
    text = unicodedata.normalize("NFC", text or "").translate(_ZW)
    return text.replace("\u0901", "\u0902")


_WORD = re.compile(f"[{DEVANAGARI}]+|[A-Za-z][A-Za-z0-9_-]*|\\d+")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "what", "who", "where", "when",
    "why", "how", "and", "or", "of", "in", "on", "at", "to", "for", "with", "which",
    "र", "को", "का", "की", "मा", "ले", "लाई", "हो", "छ", "छन्", "कुन", "के", "को", "कति",
    "कहाँ", "कसले", "कहिले", "थियो", "भयो", "पनि", "यो", "त्यो", "गर्छ", "पर्छ",
}


def tokenize_simple(text: str) -> List[str]:
    """Lower-cased words without very common function words."""
    return [w for w in (t.casefold() for t in _WORD.findall(normalize(text)))
            if w not in _STOP and len(w) > 1]


# ── Gazetteer ─────────────────────────────────────────────────────────────────

class Gazetteer:
    """Canonical entity names, their types, and their aliases."""

    def __init__(self, path: str):
        self.path = path
        self.types: Dict[str, str] = {}          # canonical → type
        self.aliases: Dict[str, str] = {}        # normalised surface → canonical
        self._nepali_re: Optional[re.Pattern] = None
        self._english_re: Optional[re.Pattern] = None
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            logger.warning(f"Gazetteer not found at {self.path}; entity extraction will be weak")
            return
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for etype, names in data.get("entities", {}).items():
            for name in names:
                canon = normalize(name).strip()
                self.types.setdefault(canon, etype)
                self.aliases[canon] = canon

        for alias, canon in data.get("aliases", {}).items():
            canon_n = normalize(canon).strip()
            if canon_n not in self.types:
                self.types[canon_n] = "OTHER"
                self.aliases[canon_n] = canon_n
            key = normalize(alias).strip()
            if re.search(f"[{DEVANAGARI}]", key):
                self.aliases[key] = canon_n
            else:
                self.aliases[key.casefold()] = canon_n

        nep = sorted((s for s in self.aliases if re.search(f"[{DEVANAGARI}]", s)), key=len, reverse=True)
        eng = sorted((s for s in self.aliases if not re.search(f"[{DEVANAGARI}]", s)), key=len, reverse=True)

        if nep:
            alt = "|".join(map(re.escape, nep))
            # start: not preceded by a Devanagari char; end: optional suffixes,
            # then not followed by a Devanagari char.
            self._nepali_re = re.compile(
                f"(?<![{DEVANAGARI}])({alt})(?={_SUFFIX_RE}{{0,2}}(?![{DEVANAGARI}]))"
            )
        if eng:
            alt = "|".join(map(re.escape, eng))
            self._english_re = re.compile(rf"(?<![A-Za-z])({alt})(?![A-Za-z])", re.IGNORECASE)

        logger.info(f"Gazetteer loaded: {len(self.types)} entities, {len(self.aliases)} surface forms")

    def canonical(self, surface: str) -> Optional[str]:
        s = normalize(surface).strip()
        return self.aliases.get(s) or self.aliases.get(s.casefold())

    def type_of(self, canonical: str) -> str:
        return self.types.get(canonical, "OTHER")

    def find(self, text: str) -> List[Tuple[int, int, str]]:
        """Return non-overlapping (start, end, canonical) matches, longest first."""
        text = normalize(text)
        spans: List[Tuple[int, int, str]] = []
        for rx, fold in ((self._nepali_re, False), (self._english_re, True)):
            if rx is None:
                continue
            for m in rx.finditer(text):
                surface = m.group(1)
                canon = self.aliases.get(surface.casefold() if fold else surface)
                if canon:
                    spans.append((m.start(1), m.end(1), canon))
        # Longest match wins: "कोशी प्रदेश" must not also yield the river "कोशी".
        spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
        taken: List[Tuple[int, int, str]] = []
        for s in spans:
            if all(s[1] <= t[0] or s[0] >= t[1] for t in taken):
                taken.append(s)
        taken.sort()
        return taken


@lru_cache(maxsize=4)
def _gazetteer(path: str) -> Gazetteer:
    return Gazetteer(path)


def get_gazetteer() -> Gazetteer:
    return _gazetteer(settings.gazetteer_path)


# ── Extractors ────────────────────────────────────────────────────────────────

def _pattern_entities(text: str, covered: List[Tuple[int, int, str]], gaz: Gazetteer) -> Set[str]:
    """'<Name> नदी' style phrases that the gazetteer does not know yet."""
    text = normalize(text)
    heads = "|".join(map(re.escape, PATTERN_HEADS))
    rx = re.compile(
        f"(?<![{DEVANAGARI}])([{DEVANAGARI}]{{2,}})\\s+({heads}){_SUFFIX_RE}{{0,2}}(?![{DEVANAGARI}])"
    )
    found: Set[str] = set()
    for m in rx.finditer(text):
        if any(not (m.end() <= s or m.start() >= e) for s, e, _ in covered):
            continue
        word, head = m.group(1), m.group(2)
        # Reject function words, case-marked words, participles (बोक्ने),
        # plurals (व्रतालुहरू), emphatics (तीनै) and quantifiers (वटा).
        if word in PATTERN_STOP or word.endswith(_PATTERN_BAD_ENDINGS):
            continue
        phrase = f"{word} {head}"
        found.add(gaz.canonical(phrase) or phrase)
    return found


def extract_gazetteer(text: str) -> List[str]:
    gaz = get_gazetteer()
    spans = gaz.find(text)
    ents = {c for _, _, c in spans}
    if settings.entity_pattern_rules:
        ents |= _pattern_entities(text, spans, gaz)
    return sorted(ents)


# LLM extraction ---------------------------------------------------------------

_LLM_PROMPT = """Extract the named entities from the text below.
Named entities are: people, places (countries, provinces, districts, cities),
mountains, rivers, lakes, national parks, temples and heritage sites,
festivals, historical periods and events, institutions, and laws.

Return ONLY a JSON array of strings, written exactly as in the text but
without case endings (write काठमाडौं, not काठमाडौंमा). No explanation.

Text:
{text}"""

_cache_lock = threading.Lock()
_cache: Optional[Dict[str, List[str]]] = None


def _cache_path() -> str:
    return os.path.join(os.path.dirname(settings.hypergraph_path), "llm_entity_cache.json")


def _load_cache() -> Dict[str, List[str]]:
    global _cache
    if _cache is None:
        try:
            with open(_cache_path(), "r", encoding="utf-8") as f:
                _cache = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            _cache = {}
    return _cache


def _save_cache() -> None:
    os.makedirs(os.path.dirname(_cache_path()) or ".", exist_ok=True)
    with open(_cache_path(), "w", encoding="utf-8") as f:
        json.dump(_cache or {}, f, ensure_ascii=False)


def _strip_suffix(word: str) -> str:
    for suf in sorted(NEPALI_SUFFIXES, key=len, reverse=True):
        if len(word) > len(suf) + 1 and word.endswith(suf):
            return word[: -len(suf)]
    return word


def extract_llm(text: str) -> List[str]:
    """Ask the LLM for entities. Falls back to [] if the model is unreachable."""
    key = hashlib.sha1(normalize(text).encode("utf-8")).hexdigest()
    with _cache_lock:
        cache = _load_cache()
        if key in cache:
            return cache[key]

    from backend import llm  # local import: llm imports settings only

    try:
        raw = llm._chat(
            [
                {"role": "system", "content": "You are a precise information extraction system."},
                {"role": "user", "content": _LLM_PROMPT.format(text=text[:2000])},
            ],
            model=settings.entity_llm_model or None,
        )
        m = re.search(r"\[.*\]", raw, re.S)
        items = json.loads(m.group(0)) if m else []
    except Exception as e:  # network error, bad JSON, model missing
        logger.warning(f"LLM entity extraction failed ({type(e).__name__}: {e}); using none")
        return []

    gaz = get_gazetteer()
    ents: Set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        name = normalize(item).strip(" .,।\"'")
        if len(name) < 2:
            continue
        name = gaz.canonical(name) or gaz.canonical(_strip_suffix(name)) or _strip_suffix(name)
        ents.add(name)

    result = sorted(ents)
    with _cache_lock:
        _load_cache()[key] = result
        _save_cache()
    return result


# ── Public API ────────────────────────────────────────────────────────────────

def extract_entities(text: str, mode: Optional[str] = None) -> List[str]:
    """Entities in `text`, as canonical names, sorted."""
    mode = (mode or settings.entity_extractor).lower()
    if not (text or "").strip():
        return []
    if mode == "llm":
        return extract_llm(text) or extract_gazetteer(text)
    if mode == "hybrid":
        return sorted(set(extract_gazetteer(text)) | set(extract_llm(text)))
    return extract_gazetteer(text)


def extract_query_entities(query: str) -> List[str]:
    """Entities in a user question. Always uses the fast gazetteer so a chat
    turn never waits on an extra LLM call; aliases cover English names."""
    return extract_gazetteer(query)


def entity_type(name: str) -> str:
    return get_gazetteer().type_of(name)


def batch_extract(texts: Iterable[str], mode: Optional[str] = None) -> List[List[str]]:
    return [extract_entities(t, mode) for t in texts]
