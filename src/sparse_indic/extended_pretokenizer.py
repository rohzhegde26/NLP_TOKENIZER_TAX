"""Extended Multi-Script Pre-Tokenizer (FW-4): Brahmic Akshara Guard, Perso-Arabic Diacritic Guard, Thai & Ethiopic."""
from __future__ import annotations

import collections
import math
import re
from typing import Dict, List, Optional, Set

from src.sparse_indic.pretokenizer import (
    AksharaBoundedPreTokenizer,
    AksharaGraphemeSegmenter,
    MorphologicalSuffixSplitter,
    is_bare_dependent_char,
    is_brahmic_char,
)

# Multi-script word regex covering Latin, Indic Brahmic, Perso-Arabic, Thai, Ethiopic, Ol Chiki
MULTISCRIPT_WORD_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u0900-\u0D7F\u0E00-\u0E7F\u1200-\u137F\u1C50-\u1C7F\w]+"
    r"(?:-[\u0600-\u06FF\u0750-\u077F\u0900-\u0D7F\u0E00-\u0E7F\u1200-\u137F\u1C50-\u1C7F\w]+)*"
    r"|[^\s\w]|\s+",
    re.UNICODE,
)

MULTISCRIPT_TOKEN_ONLY_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u0900-\u0D7F\u0E00-\u0E7F\u1200-\u137F\u1C50-\u1C7F\w]+|[^\s\w]",
    re.UNICODE,
)

# Perso-Arabic combining harakat / diacritics that must never start a standalone subword token
ARABIC_COMBINING_RANGES = (
    (0x0610, 0x061A),
    (0x064B, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06DC),
    (0x06DF, 0x06E4),
    (0x06E7, 0x06E8),
    (0x06EA, 0x06ED),
)

# Thai combining vowels & tone marks that attach to a preceding base consonant
THAI_COMBINING_MARKS = frozenset({
    0x0E31,  # MAI HAN-AKAT
    0x0E34, 0x0E35, 0x0E36, 0x0E37, 0x0E38, 0x0E39, 0x0E3A,  # Upper/lower vowels + phinthu
    0x0E47, 0x0E48, 0x0E49, 0x0E4A, 0x0E4B, 0x0E4C, 0x0E4D, 0x0E4E,  # Tone marks & diacritics
})


def is_arabic_combining_mark(c: str) -> bool:
    cp = ord(c)
    for lo, hi in ARABIC_COMBINING_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def is_thai_combining_mark(c: str) -> bool:
    return ord(c) in THAI_COMBINING_MARKS


def is_extended_bare_dependent_char(c: str) -> bool:
    """Return True if c is a dependent mark that must not start a subword in any supported script."""
    if is_bare_dependent_char(c):
        return True
    if is_arabic_combining_mark(c):
        return True
    if is_thai_combining_mark(c):
        return True
    return False


def segment_extended_graphemes(word: str) -> List[str]:
    """Segment word into script-safe grapheme clusters across Brahmic, Perso-Arabic, Thai, Ol Chiki, Ethiopic."""
    if not word:
        return []
    # Delegate pure Indic Brahmic chunks to AksharaGraphemeSegmenter
    if any(is_brahmic_char(c) for c in word):
        return AksharaGraphemeSegmenter().segment_word(word)

    clusters: List[str] = []
    for c in word:
        if clusters and (is_arabic_combining_mark(c) or is_thai_combining_mark(c) or c in ("\u200c", "\u200d")):
            clusters[-1] += c
        else:
            clusters.append(c)
    return clusters


class ExtendedMorphologicalSuffixSplitter(MorphologicalSuffixSplitter):
    """Extends inflectional paradigms to Urdu, Sindhi, Kashmiri, Maithili, Sanskrit, and Manipuri."""

    EXTENDED_PARADIGMS: Dict[str, List[str]] = {
        **MorphologicalSuffixSplitter.INFLECTIONAL_PARADIGMS,
        "urd_Arab": ["وں", "یں", "یوں", "وں", "نے", "کو", "سے", "میں", "پر", "کے", "کی", "کا", "والے", "والی"],
        "snd_Arab": ["ن", "ون", "ين", "جي", "جو", "جا", "۾", "تي", "کان", "سان", "لاءِ"],
        "kas_Arab": ["ن", "س", "ہ", "منز", "پٮ۪ٹھ", "سۭتؠ", "ہُند", "ہٕنز"],
        "mai_Deva": ["सब", "सभ", "केँ", "सँ", "मे", "पर", "केर", "कें", "सभक", "लोकनि"],
        "san_Deva": ["स्य", "आम्", "एषु", "भिः", "भ्यः", "आन्", "एण", "एन", "आत्", "अस्य", "आनाम्", "तम्"],
        "mni_Beng": ["সিং", "শিং", "দা", "না", "গী", "বু", "দগী", "লোইনা", "খোই"],
        "sat_Olck": ["ᱠᱚ", "ᱨᱮ", "ᱛᱮ", "ᱠᱷᱚᱱ", "ᱞᱟᱹᱜᱤᱫ", "ᱟᱜ"],
        "amh_Ethi": ["ዎች", "ኦች", "አችን", "አቸው", "ነት", "ኛ", "ው", "ዋ"],
        "tha_Thai": [],
    }

    def __init__(self, learned_suffixes: Optional[Dict[str, List[str]]] = None):
        self.patterns: Dict[str, List[str]] = {}
        for lang, sfx_list in self.EXTENDED_PARADIGMS.items():
            combined = set(sfx_list)
            if learned_suffixes and lang in learned_suffixes:
                combined.update(learned_suffixes[lang])
            self.patterns[lang] = sorted(combined, key=len, reverse=True)

    def learn_from_corpus(self, texts: List[str], lang: str, top_k: int = 25) -> List[str]:
        if lang == "tha_Thai":
            return []
        words: Set[str] = set()
        script_word_re = re.compile(
            r"[\u0600-\u06FF\u0750-\u077F\u0900-\u0D7F\u1200-\u137F\u1C50-\u1C7F]+",
            re.UNICODE,
        )
        for t in texts:
            for w in script_word_re.findall(t):
                if len(w) >= 5:
                    words.add(w)

        sfx_to_stems: Dict[str, Set[str]] = collections.defaultdict(set)
        for w in words:
            for k in range(2, min(7, len(w) - 2)):
                stem = w[:-k]
                sfx = w[-k:]
                if not is_extended_bare_dependent_char(sfx[0]):
                    sfx_to_stems[sfx].add(stem[-1])

        scored = []
        for sfx, end_chars in sfx_to_stems.items():
            if len(end_chars) >= 5:
                scored.append((len(end_chars) * math.log(1 + len(sfx)), sfx))

        scored.sort(reverse=True)
        discovered = [sfx for _, sfx in scored[:top_k]]
        existing = set(self.patterns.get(lang, []))
        existing.update(discovered)
        self.patterns[lang] = sorted(existing, key=len, reverse=True)
        return discovered

    def split_word(self, word: str, lang: Optional[str] = None) -> List[str]:
        if not lang or lang not in self.patterns or len(word) < 4 or lang == "tha_Thai":
            return [word]

        for sfx in self.patterns[lang]:
            if word.endswith(sfx) and len(word) > len(sfx) + 1:
                stem = word[: -len(sfx)]
                if is_extended_bare_dependent_char(sfx[0]):
                    stem = stem + sfx[0]
                    clean_sfx = sfx[1:]
                    if clean_sfx:
                        return [stem, clean_sfx]
                else:
                    return [stem, sfx]
        return [word]


class ExtendedMultiScriptPreTokenizer(AksharaBoundedPreTokenizer):
    """Multi-script pre-tokenizer enforcing grapheme/akshara/diacritic guards across all 21 extended languages."""

    def __init__(self, enforce_single_word: bool = True):
        super().__init__(enforce_single_word=enforce_single_word)
        self.suffix_splitter = ExtendedMorphologicalSuffixSplitter()

    def pretokenize(self, text: str, lang: Optional[str] = None) -> List[str]:
        if not text:
            return []
        tokens = MULTISCRIPT_TOKEN_ONLY_RE.findall(text)
        output_chunks: List[str] = []
        for token in tokens:
            if re.match(r"[^\w\s]", token) and not any(
                0x0600 <= ord(c) <= 0x1C7F for c in token
            ):
                output_chunks.append(token)
                continue
            morps = self.suffix_splitter.split_word(token, lang=lang)
            for m in morps:
                output_chunks.extend(segment_extended_graphemes(m))
        return output_chunks

    def is_valid_subword(self, subword: str) -> bool:
        if not subword:
            return False
        stripped = subword.lstrip(" \t\n\r")
        if not stripped:
            return True
        return not is_extended_bare_dependent_char(stripped[0])
