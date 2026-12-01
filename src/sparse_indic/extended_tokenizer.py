"""Extended Multi-Script SPARSE-INDIC Trainer & Tokenizer (FW-4: 21 Non-English Languages across 13 Scripts)."""
from __future__ import annotations

import collections
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.sparse_indic.extended_pretokenizer import (
    ExtendedMultiScriptPreTokenizer,
    MULTISCRIPT_TOKEN_ONLY_RE,
    MULTISCRIPT_WORD_RE,
    segment_extended_graphemes,
)
from src.sparse_indic.scaffold_bpe import LanguageBank
from src.sparse_indic.script_fallback import (
    ALL_SCRIPT_OFFSET_TOKENS,
    DEFAULT_REGISTRY,
    GeneralizedScriptFallbackHandler,
    offset_to_token,
    token_to_offset,
)


class ExtendedScaffoldBPETrainer:
    """Trains decoupled 8,192-token language banks across Brahmic, Perso-Arabic, Ol Chiki, Thai, and Ethiopic."""

    def __init__(
        self,
        bank_size: int = 8192,
        scaffold_threshold_tau: int = 4,
        high_pmi_stem_slots: int = 3200,
    ):
        self.bank_size = bank_size
        self.tau = scaffold_threshold_tau
        self.high_pmi_stem_slots = high_pmi_stem_slots
        self.pretokenizer = ExtendedMultiScriptPreTokenizer()

    def train(self, texts: List[str], lang_code: str) -> LanguageBank:
        """Train a single decoupled language bank strictly on monolingual training texts."""
        self.pretokenizer.suffix_splitter.learn_from_corpus(texts, lang_code)

        word_freqs = collections.Counter()
        for text in texts:
            for w in MULTISCRIPT_TOKEN_ONLY_RE.findall(text):
                if w:
                    word_freqs[w] += 1

        char_freqs = collections.Counter()
        split_words: Dict[Tuple[str, ...], int] = {}

        for word, count in word_freqs.items():
            morphemes = self.pretokenizer.suffix_splitter.split_word(word, lang=lang_code)
            for m in morphemes:
                graphemes = segment_extended_graphemes(m)
                if not graphemes:
                    continue
                pieces = tuple(graphemes)
                split_words[pieces] = split_words.get(pieces, 0) + count
                for p in pieces:
                    if self.pretokenizer.is_valid_subword(p):
                        char_freqs[p] += count

        vocab_set = {p for p in char_freqs.keys() if self.pretokenizer.is_valid_subword(p)}
        merges: List[Tuple[str, str]] = []
        target_merges = max(500, self.bank_size - len(vocab_set) - self.high_pmi_stem_slots)

        batch_size = 30
        while len(merges) < target_merges:
            pair_counts = collections.Counter()
            for word_tuple, count in split_words.items():
                for i in range(len(word_tuple) - 1):
                    pair_counts[(word_tuple[i], word_tuple[i + 1])] += count

            if not pair_counts:
                break

            selected_pairs: Dict[Tuple[str, str], str] = {}
            used_symbols: Set[str] = set()
            for pair, _ in pair_counts.most_common(batch_size * 4):
                cand = pair[0] + pair[1]
                if (
                    self.pretokenizer.is_valid_subword(cand)
                    and pair[0] not in used_symbols
                    and pair[1] not in used_symbols
                ):
                    selected_pairs[pair] = cand
                    used_symbols.add(pair[0])
                    used_symbols.add(pair[1])
                    merges.append(pair)
                    vocab_set.add(cand)
                    if len(merges) >= target_merges or len(selected_pairs) >= batch_size:
                        break

            if not selected_pairs:
                break

            new_split_words: Dict[Tuple[str, ...], int] = {}
            for word_tuple, count in split_words.items():
                new_tuple = []
                i = 0
                while i < len(word_tuple):
                    if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i + 1]) in selected_pairs:
                        new_tuple.append(selected_pairs[(word_tuple[i], word_tuple[i + 1])])
                        i += 2
                    else:
                        new_tuple.append(word_tuple[i])
                        i += 1
                t_key = tuple(new_tuple)
                new_split_words[t_key] = new_split_words.get(t_key, 0) + count
            split_words = new_split_words

        # Scaffold Token Pruning
        post_counts = collections.Counter()
        for word_tuple, count in split_words.items():
            for piece in word_tuple:
                post_counts[piece] += count

        retained_vocab: List[str] = []
        pruned_scaffold_count = 0
        for tok in vocab_set:
            if not self.pretokenizer.is_valid_subword(tok):
                continue
            if post_counts[tok] < self.tau and len(tok) > 1:
                pruned_scaffold_count += 1
            else:
                retained_vocab.append(tok)

        # Reallocate freed slots to high-PMI stems/subwords
        slots_needed = self.bank_size - len(retained_vocab)
        if slots_needed > 0:
            total_char_occ = max(1, sum(char_freqs.values()))
            candidate_stems: Dict[str, float] = {}
            for word, count in word_freqs.items():
                morps = self.pretokenizer.suffix_splitter.split_word(word, lang=lang_code)
                for m in morps:
                    if 2 <= len(m) <= 14 and self.pretokenizer.is_valid_subword(m):
                        grs = segment_extended_graphemes(m)
                        if len(grs) >= 2:
                            p_joint = count / total_char_occ
                            p_indep = 1.0
                            for g in grs[:3]:
                                p_indep *= max(1e-6, char_freqs.get(g, 1) / total_char_occ)
                            pmi = max(0.1, math.log(max(1e-9, p_joint / p_indep) + 1.0))
                        else:
                            pmi = 1.0
                        candidate_stems[m] = candidate_stems.get(m, 0.0) + count * (1.0 + 0.25 * pmi)
                if 2 <= len(word) <= 14 and self.pretokenizer.is_valid_subword(word):
                    candidate_stems[word] = candidate_stems.get(word, 0.0) + count

            retained_set = set(retained_vocab)
            for stem, _ in sorted(candidate_stems.items(), key=lambda x: x[1], reverse=True):
                if len(retained_vocab) >= self.bank_size:
                    break
                if stem not in retained_set and self.pretokenizer.is_valid_subword(stem):
                    retained_vocab.append(stem)
                    retained_set.add(stem)

        # Fill any remaining slots with valid subword n-grams from training corpus
        if len(retained_vocab) < self.bank_size:
            retained_set = set(retained_vocab)
            ngram_counts = collections.Counter()
            for text in texts:
                for w in MULTISCRIPT_TOKEN_ONLY_RE.findall(text):
                    grs = segment_extended_graphemes(w)
                    for n in (2, 3, 4):
                        for j in range(len(grs) - n + 1):
                            sub = "".join(grs[j : j + n])
                            if self.pretokenizer.is_valid_subword(sub):
                                ngram_counts[sub] += 1
            for ng, _ in ngram_counts.most_common():
                if len(retained_vocab) >= self.bank_size:
                    break
                if ng not in retained_set:
                    retained_vocab.append(ng)
                    retained_set.add(ng)

        # Deterministic padding only if corpus has fewer than bank_size unique valid substrings
        pad_idx = 0
        retained_set = set(retained_vocab)
        while len(retained_vocab) < self.bank_size:
            tok = f"<BANK_RESERVE_{lang_code}_{pad_idx}>"
            if tok not in retained_set:
                retained_vocab.append(tok)
                retained_set.add(tok)
            pad_idx += 1

        return LanguageBank(
            lang_code=lang_code,
            vocab=retained_vocab[: self.bank_size],
            merges=merges,
            pruned_scaffold_count=pruned_scaffold_count,
        )


class ExtendedSparseIndicTokenizer:
    """Unified 21-language Multi-Script SPARSE-INDIC Tokenizer with 100% lossless reconstruction."""

    UNI_START_TOKEN = "<UNI_START>"
    UNI_END_TOKEN = "<UNI_END>"

    def __init__(self, core_vocab: List[str], banks: Dict[str, LanguageBank]):
        self.core_vocab = core_vocab
        self.banks = banks
        self.core_to_id = {tok: idx for idx, tok in enumerate(core_vocab)}
        self.id_to_core = {idx: tok for idx, tok in enumerate(core_vocab)}
        self.pretokenizer = ExtendedMultiScriptPreTokenizer()
        self.fallback_handler = GeneralizedScriptFallbackHandler(self.core_to_id, self.id_to_core)

        self.bank_offsets: Dict[str, int] = {}
        curr_offset = len(core_vocab)
        for lang_code in sorted(banks.keys()):
            self.bank_offsets[lang_code] = curr_offset
            curr_offset += len(banks[lang_code].vocab)
        self.total_vocab_size = curr_offset

    def _encode_active_script_oov(self, c: str, lang_code: Optional[str]) -> Optional[int]:
        """Encode c as a 1-token relative offset ONLY when c belongs to lang_code's own script block."""
        spec = DEFAULT_REGISTRY.get_spec_for_lang(lang_code)
        if spec is None:
            return None
        cp = ord(c)
        if spec.base <= cp < spec.base + spec.size:
            tok_str = offset_to_token(cp - spec.base)
            return self.core_to_id.get(tok_str) if tok_str else None
        for start_cp, end_cp, off_base in spec.extra_ranges:
            if start_cp <= cp <= end_cp:
                tok_str = offset_to_token(off_base + (cp - start_cp))
                return self.core_to_id.get(tok_str) if tok_str else None
        return None

    def _encode_alien_char(self, c: str) -> List[int]:
        """Lossless fallback for rare characters outside both core_vocab and the active script block."""
        start_id = self.core_to_id.get(self.UNI_START_TOKEN)
        end_id = self.core_to_id.get(self.UNI_END_TOKEN)
        if start_id is None or end_id is None:
            return [self.core_to_id.get("<unk>", 1)]
        hex_str = f"{ord(c):X}"
        return [start_id] + [self.core_to_id[ch] for ch in hex_str] + [end_id]

    def tokenize_piece(
        self,
        piece: str,
        bank: Optional[LanguageBank],
        dropout_prob: float = 0.0,
    ) -> List[str]:
        if not piece:
            return []
        vocab_map = bank.token_to_id if bank is not None else self.core_to_id
        if piece in vocab_map and dropout_prob == 0.0:
            return [piece]

        tokens = []
        i = 0
        n = len(piece)
        while i < n:
            best_k = i + 1
            max_span = min(n, i + 16)
            for k in range(max_span, i, -1):
                sub = piece[i:k]
                if sub in vocab_map:
                    if dropout_prob > 0.0 and random.random() < dropout_prob and k > i + 1:
                        continue
                    best_k = k
                    break
            tokens.append(piece[i:best_k])
            i = best_k
        return tokens

    def encode(
        self,
        text: str,
        lang_code: Optional[str] = None,
        dropout_prob: float = 0.0,
    ) -> List[int]:
        if not text:
            return []

        bank = self.banks.get(lang_code) if lang_code else None
        bank_offset = self.bank_offsets.get(lang_code, len(self.core_vocab)) if lang_code else 0

        chunks = MULTISCRIPT_WORD_RE.findall(text)
        token_ids: List[int] = []

        for chunk in chunks:
            if chunk.isspace():
                for c in chunk:
                    if c in self.core_to_id:
                        token_ids.append(self.core_to_id[c])
                    else:
                        token_ids.extend(self._encode_alien_char(c))
                continue

            if bank and chunk in bank.token_to_id and dropout_prob == 0.0:
                token_ids.append(bank_offset + bank.token_to_id[chunk])
                continue

            if chunk in self.core_to_id and dropout_prob == 0.0:
                token_ids.append(self.core_to_id[chunk])
                continue

            morphemes = self.pretokenizer.suffix_splitter.split_word(chunk, lang=lang_code)
            for m in morphemes:
                subwords = self.tokenize_piece(m, bank, dropout_prob=dropout_prob)
                for sw in subwords:
                    if bank and sw in bank.token_to_id:
                        token_ids.append(bank_offset + bank.token_to_id[sw])
                    elif sw in self.core_to_id:
                        token_ids.append(self.core_to_id[sw])
                    else:
                        for char in sw:
                            if bank and char in bank.token_to_id:
                                token_ids.append(bank_offset + bank.token_to_id[char])
                            elif char in self.core_to_id:
                                token_ids.append(self.core_to_id[char])
                            else:
                                fb_id = self._encode_active_script_oov(char, lang_code)
                                if fb_id is not None:
                                    token_ids.append(fb_id)
                                else:
                                    token_ids.extend(self._encode_alien_char(char))

        return token_ids

    def decode(self, token_ids: List[int], lang_code: Optional[str] = None) -> str:
        pieces: List[str] = []
        core_len = len(self.core_vocab)
        start_id = self.core_to_id.get(self.UNI_START_TOKEN, -1)
        end_id = self.core_to_id.get(self.UNI_END_TOKEN, -1)

        i = 0
        n = len(token_ids)
        while i < n:
            tid = token_ids[i]
            if tid == start_id:
                hex_chars = []
                i += 1
                while i < n and token_ids[i] != end_id:
                    hex_chars.append(self.id_to_core.get(token_ids[i], ""))
                    i += 1
                if i < n and token_ids[i] == end_id:
                    i += 1
                try:
                    pieces.append(chr(int("".join(hex_chars), 16)))
                except ValueError:
                    pass
                continue

            if tid < core_len:
                tok_str = self.id_to_core.get(tid, "")
                if token_to_offset(tok_str) is not None:
                    char = DEFAULT_REGISTRY.decode_offset_token(tok_str, lang_code)
                    pieces.append(char if char else tok_str)
                else:
                    pieces.append(tok_str)
            else:
                for b_code, b_offset in self.bank_offsets.items():
                    bank = self.banks[b_code]
                    if b_offset <= tid < b_offset + len(bank.vocab):
                        pieces.append(bank.id_to_token.get(tid - b_offset, ""))
                        break
            i += 1

        return "".join(pieces)

    @classmethod
    def load_from_dir(cls, core_path: Path, banks_dir: Path) -> "ExtendedSparseIndicTokenizer":
        with open(core_path, "r", encoding="utf-8") as f:
            core_vocab = json.load(f)
        banks = {}
        for p in sorted(banks_dir.glob("*.json")):
            bank = LanguageBank.load(p)
            banks[bank.lang_code] = bank
        return cls(core_vocab=core_vocab, banks=banks)
