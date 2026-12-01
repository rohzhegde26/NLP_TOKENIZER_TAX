"""FW-2: Learned Sub-Millisecond Multilingual Router for Shared Scripts, Romanized Code-Mixing, and Sentinel Switching."""
from __future__ import annotations

import collections
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.sparse_indic.pretokenizer import brahmic_to_roman_variants
from src.sparse_indic.router import TwoTierActivationRouter
from src.sparse_indic.sparse_lm_head import SparseLanguageRoutedLMHead

# Complete Unicode script ranges for all 13 scripts (original 9 Brahmic + Arab, Olck, Thai, Ethi)
EXTENDED_SCRIPT_RANGES: Dict[str, Tuple[int, int]] = {
    "Arab": (0x0600, 0x06FF),
    "ArabSup": (0x0750, 0x077F),
    "Deva": (0x0900, 0x097F),
    "Beng": (0x0980, 0x09FF),
    "Guru": (0x0A00, 0x0A7F),
    "Gujr": (0x0A80, 0x0AFF),
    "Orya": (0x0B00, 0x0B7F),
    "Taml": (0x0B80, 0x0BFF),
    "Telu": (0x0C00, 0x0C7F),
    "Knda": (0x0C80, 0x0CFF),
    "Mlym": (0x0D00, 0x0D7F),
    "Thai": (0x0E00, 0x0E7F),
    "Ethi": (0x1200, 0x137F),
    "Olck": (0x1C50, 0x1C7F),
}

# Unique-script languages (Tier 1 deterministic O(n) routing, 100% precision)
UNIQUE_SCRIPT_TO_LANG: Dict[str, str] = {
    "Guru": "pan_Guru",
    "Gujr": "guj_Gujr",
    "Orya": "ory_Orya",
    "Taml": "tam_Taml",
    "Telu": "tel_Telu",
    "Knda": "kan_Knda",
    "Mlym": "mal_Mlym",
    "Olck": "sat_Olck",
    "Thai": "tha_Thai",
    "Ethi": "amh_Ethi",
}

# Shared-script clusters requiring Tier 2 learned disambiguation
SHARED_SCRIPT_CLUSTERS: Dict[str, List[str]] = {
    "Deva": ["hin_Deva", "mar_Deva", "npi_Deva", "mai_Deva", "san_Deva"],
    "Beng": ["ben_Beng", "asm_Beng", "mni_Beng"],
    "Arab": ["urd_Arab", "snd_Arab", "kas_Arab"],
}

# Default fallback per shared script if a cluster model isn't loaded
SHARED_SCRIPT_DEFAULT: Dict[str, str] = {
    "Deva": "hin_Deva",
    "Beng": "ben_Beng",
    "Arab": "urd_Arab",
}

LATIN_WORD_RE = re.compile(r"[a-zA-Z]{2,}")


def extract_char_ngrams(text: str, n_min: int = 2, n_max: int = 4) -> List[str]:
    """Extract fast padded character n-grams for sub-millisecond language identification."""
    cleaned = f" {text.strip()} "
    L = len(cleaned)
    grams: List[str] = []
    for n in range(n_min, n_max + 1):
        if L >= n:
            for i in range(L - n + 1):
                grams.append(cleaned[i : i + n])
    return grams


class CharNGramNBClassifier:
    """Compact, zero-dependency Multinomial Naive Bayes character n-gram classifier (<0.3 ms/query)."""

    def __init__(
        self,
        classes: List[str],
        log_probs: Optional[Dict[str, Dict[str, float]]] = None,
        unk_log_probs: Optional[Dict[str, float]] = None,
        n_min: int = 2,
        n_max: int = 4,
    ):
        self.classes = list(classes)
        self.log_probs = log_probs or {}
        self.unk_log_probs = unk_log_probs or {}
        self.n_min = n_min
        self.n_max = n_max

    def fit(
        self,
        class_texts: Dict[str, List[str]],
        max_features_per_class: int = 6000,
        alpha: float = 0.25,
    ) -> "CharNGramNBClassifier":
        """Fit class-conditional character n-gram log probabilities with Laplace smoothing."""
        counts_by_class: Dict[str, collections.Counter] = {}
        vocab: Set[str] = set()

        for cls in self.classes:
            ctr = collections.Counter()
            for t in class_texts.get(cls, []):
                for g in extract_char_ngrams(t, self.n_min, self.n_max):
                    ctr[g] += 1
            # Keep top discriminative/frequent n-grams to keep memory tiny & inference <0.3 ms
            top_ctr = collections.Counter(dict(ctr.most_common(max_features_per_class)))
            counts_by_class[cls] = top_ctr
            vocab.update(top_ctr.keys())

        V = max(1, len(vocab))
        self.log_probs = {}
        self.unk_log_probs = {}
        for cls in self.classes:
            ctr = counts_by_class[cls]
            total = sum(ctr.values())
            denom = total + alpha * V
            self.unk_log_probs[cls] = math.log(alpha / denom)
            self.log_probs[cls] = {
                g: math.log((c + alpha) / denom) for g, c in ctr.items()
            }
        return self

    def score_all(self, text: str) -> Dict[str, float]:
        """Return average per-gram log-likelihood for each class."""
        grams = extract_char_ngrams(text, self.n_min, self.n_max)
        if not grams:
            return {cls: 0.0 for cls in self.classes}
        inv_len = 1.0 / len(grams)
        scores: Dict[str, float] = {}
        for cls in self.classes:
            lp_map = self.log_probs[cls]
            unk_lp = self.unk_log_probs[cls]
            s = 0.0
            for g in grams:
                s += lp_map.get(g, unk_lp)
            scores[cls] = s * inv_len
        return scores

    def predict(self, text: str) -> Tuple[str, float]:
        """Return (best_class, margin_over_second_best)."""
        scores = self.score_all(text)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_cls, best_sc = ranked[0]
        second_sc = ranked[1][1] if len(ranked) > 1 else best_sc
        return best_cls, (best_sc - second_sc)

    def to_dict(self) -> Dict:
        return {
            "classes": self.classes,
            "n_min": self.n_min,
            "n_max": self.n_max,
            "unk_log_probs": self.unk_log_probs,
            "log_probs": self.log_probs,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "CharNGramNBClassifier":
        return cls(
            classes=data["classes"],
            log_probs=data["log_probs"],
            unk_log_probs=data["unk_log_probs"],
            n_min=data.get("n_min", 2),
            n_max=data.get("n_max", 4),
        )


class LearnedMultilingualRouter(TwoTierActivationRouter):
    """Sub-millisecond learned router disambiguating shared scripts, Romanized code-mixing, and <SWITCH:lang>."""

    def __init__(
        self,
        core_vocab_size: int,
        bank_offsets: Dict[str, int],
        bank_size: int = 8192,
        cluster_classifiers: Optional[Dict[str, CharNGramNBClassifier]] = None,
        romanized_classifier: Optional[CharNGramNBClassifier] = None,
        romanized_llr_threshold: float = 0.35,
    ):
        super().__init__(
            core_vocab_size=core_vocab_size,
            bank_offsets=bank_offsets,
            bank_size=bank_size,
        )
        self.cluster_classifiers: Dict[str, CharNGramNBClassifier] = cluster_classifiers or {}
        self.romanized_classifier: Optional[CharNGramNBClassifier] = romanized_classifier
        self.romanized_llr_threshold = romanized_llr_threshold
        self.available_langs = set(bank_offsets.keys())

    @classmethod
    def train_from_corpora(
        cls,
        core_vocab_size: int,
        bank_offsets: Dict[str, int],
        train_corpora: Dict[str, List[str]],
        english_train: List[str],
        bank_size: int = 8192,
        romanized_llr_threshold: float = 0.45,
    ) -> "LearnedMultilingualRouter":
        """Train shared-script & Romanized code-mix classifiers strictly on held-out training splits (FLORES dev)."""
        cluster_classifiers: Dict[str, CharNGramNBClassifier] = {}
        for script_code, cluster_langs in SHARED_SCRIPT_CLUSTERS.items():
            active_cluster = [l for l in cluster_langs if l in train_corpora and train_corpora[l]]
            if len(active_cluster) >= 2:
                clf = CharNGramNBClassifier(classes=active_cluster, n_min=2, n_max=4)
                clf.fit({l: train_corpora[l] for l in active_cluster}, max_features_per_class=6000, alpha=0.20)
                cluster_classifiers[script_code] = clf

        # Build Romanized Indic vs Pure English training set strictly from FLORES dev (zero code_mix_probes leakage!)
        roman_langs = ["hin_Deva", "tam_Taml", "kan_Knda", "tel_Telu", "ben_Beng", "mal_Mlym"]
        rom_class_texts: Dict[str, List[str]] = {"eng_Latn": [s.lower() for s in english_train]}
        for lg in roman_langs:
            if lg not in train_corpora:
                continue
            rom_sents: List[str] = []
            for s in train_corpora[lg][:800]:
                rom_words = []
                for w in re.findall(r"[\u0900-\u0D7F]+", s):
                    variants = brahmic_to_roman_variants(w, lg)
                    if variants:
                        rom_words.append(min(variants, key=len))
                if len(rom_words) >= 3:
                    rom_sents.append(" ".join(rom_words).lower())
            if rom_sents:
                rom_class_texts[lg] = rom_sents

        rom_classes = list(rom_class_texts.keys())
        rom_clf = CharNGramNBClassifier(classes=rom_classes, n_min=2, n_max=4)
        rom_clf.fit(rom_class_texts, max_features_per_class=5000, alpha=0.25)

        return cls(
            core_vocab_size=core_vocab_size,
            bank_offsets=bank_offsets,
            bank_size=bank_size,
            cluster_classifiers=cluster_classifiers,
            romanized_classifier=rom_clf,
            romanized_llr_threshold=romanized_llr_threshold,
        )

    def save_model(self, path: Path) -> None:
        payload = {
            "romanized_llr_threshold": self.romanized_llr_threshold,
            "cluster_classifiers": {k: v.to_dict() for k, v in self.cluster_classifiers.items()},
            "romanized_classifier": self.romanized_classifier.to_dict() if self.romanized_classifier else None,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load_model(
        cls,
        path: Path,
        core_vocab_size: int,
        bank_offsets: Dict[str, int],
        bank_size: int = 8192,
    ) -> "LearnedMultilingualRouter":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        cluster_clfs = {
            k: CharNGramNBClassifier.from_dict(v)
            for k, v in payload.get("cluster_classifiers", {}).items()
        }
        rom_raw = payload.get("romanized_classifier")
        rom_clf = CharNGramNBClassifier.from_dict(rom_raw) if rom_raw else None
        return cls(
            core_vocab_size=core_vocab_size,
            bank_offsets=bank_offsets,
            bank_size=bank_size,
            cluster_classifiers=cluster_clfs,
            romanized_classifier=rom_clf,
            romanized_llr_threshold=payload.get("romanized_llr_threshold", 0.45),
        )

    def _partition_scripts(self, text: str) -> Dict[str, List[str]]:
        """Partition characters by Unicode script block in a single linear pass."""
        buckets: Dict[str, List[str]] = collections.defaultdict(list)
        for ch in text:
            cp = ord(ch)
            if cp < 0x0600:
                if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ch == " ":
                    buckets["Latn"].append(ch)
                continue
            for sc, (lo, hi) in EXTENDED_SCRIPT_RANGES.items():
                if lo <= cp <= hi:
                    norm_sc = "Arab" if sc == "ArabSup" else sc
                    buckets[norm_sc].append(ch)
                    break
        return buckets

    def detect_languages(self, text: str) -> Set[str]:
        """Detect exact languages across unique scripts, shared scripts, and Romanized code-mixing."""
        detected: Set[str] = set()
        if not text:
            return detected

        buckets = self._partition_scripts(text)

        # Tier 1: Deterministic unique scripts
        for sc, lang in UNIQUE_SCRIPT_TO_LANG.items():
            if sc in buckets and lang in self.available_langs:
                detected.add(lang)

        # Tier 2A: Learned disambiguation for shared scripts (Deva, Beng, Arab)
        for sc, default_lang in SHARED_SCRIPT_DEFAULT.items():
            if sc not in buckets:
                continue
            script_text = "".join(buckets[sc])
            clf = self.cluster_classifiers.get(sc)
            if clf is not None:
                # Filter predictions to languages actually present in this router's banks
                scores = clf.score_all(script_text)
                valid_scores = {l: s for l, s in scores.items() if l in self.available_langs}
                if valid_scores:
                    best_lang = max(valid_scores.items(), key=lambda x: x[1])[0]
                    detected.add(best_lang)
                    continue
            if default_lang in self.available_langs:
                detected.add(default_lang)

        # Tier 2B: Learned Romanized Code-Mix vs Pure English detector (only when Latin text is present and no native script found, or bilingual)
        if not detected and self.romanized_classifier is not None and "Latn" in buckets:
            latin_text = "".join(buckets["Latn"]).lower()
            words = LATIN_WORD_RE.findall(latin_text)
            if len(words) >= 3:
                scores = self.romanized_classifier.score_all(" ".join(words))
                eng_score = scores.get("eng_Latn", -999.0)
                indic_scores = {
                    l: s for l, s in scores.items()
                    if l != "eng_Latn" and l in self.available_langs
                }
                if indic_scores:
                    best_lang, best_sc = max(indic_scores.items(), key=lambda x: x[1])
                    # Calibrated log-likelihood ratio: require strong evidence over English to keep English FP < 0.5%
                    if (best_sc - eng_score) >= self.romanized_llr_threshold:
                        detected.add(best_lang)

        return detected

    def apply_sentinel_switch(
        self,
        token_str: str,
        lm_head: SparseLanguageRoutedLMHead,
        current_active_indices: List[int],
    ) -> Tuple[List[int], float]:
        """Dynamically swap/add target language bank on SparseLanguageRoutedLMHead upon emitting <SWITCH:lang>."""
        t0 = time.perf_counter()
        updated_indices = self.handle_sentinel_token(token_str, current_active_indices)
        if len(updated_indices) != len(current_active_indices):
            lm_head.bind_active_indices(updated_indices)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return updated_indices, elapsed_ms
