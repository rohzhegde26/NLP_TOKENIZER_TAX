"""FW-4 Builder: Construct 21-Language Extended SPARSE-INDIC (12 Original Brahmic + 9 Non-Brahmic/Scheduled/Global)."""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set
import yaml

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.loader import get_belebele_data, get_flores_sentences
from scripts.build_sparse_indic import build_core_vocabulary, get_strict_train_corpus
from src.sparse_indic.extended_tokenizer import ExtendedScaffoldBPETrainer, ExtendedSparseIndicTokenizer
from src.sparse_indic.scaffold_bpe import LanguageBank
from src.sparse_indic.script_fallback import ALL_SCRIPT_OFFSET_TOKENS, LANG_TO_SCRIPT

EXT_CONFIG_PATH = REPO_ROOT / "configs" / "languages_extended.yaml"
EXT_BANKS_DIR = REPO_ROOT / "data" / "sparse_indic_extended_banks"
EXT_CORE_PATH = REPO_ROOT / "data" / "core_vocab_extended.json"
EXT_META_PATH = REPO_ROOT / "data" / "sparse_indic_extended_tokenizer.json"


def load_extended_languages_config() -> Dict:
    with open(EXT_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["languages"]


def build_extended_core_vocabulary(
    english_train: List[str],
    indic_brahmic_train: Dict[str, List[str]],
    all_lang_codes: List[str],
    core_vocab_size: int = 32000,
) -> List[str]:
    """Build 32k Always-On Core with 384 generalized script-relative offset tokens + 21 switch sentinels."""
    prefix_tokens: List[str] = [
        "<pad>", "<unk>", "<s>", "</s>", "\n", "\t", "\r", " ", "\xa0",
        "\u200b", "\u200c", "\u200d", "\u200e", "\u200f", "\u061c", "\ufeff",
        ExtendedSparseIndicTokenizer.UNI_START_TOKEN,
        ExtendedSparseIndicTokenizer.UNI_END_TOKEN,
    ]
    # 384 Script-Relative Fallback Tokens (<BRAHMIC_0x00..7F> + <SCRIPT_0x80..FF> + <SCRIPT_0x100..17F>)
    prefix_tokens.extend(ALL_SCRIPT_OFFSET_TOKENS)
    # 21 Switch Sentinels
    for lang in sorted(all_lang_codes):
        prefix_tokens.append(f"<SWITCH:{lang}>")
    # Common Arabic/Ethiopic/Thai/General punctuation & directional marks
    extra_punct = ["،", "؛", "؟", "۔", "«", "»", "‘", "’", "“", "”", "—", "–", "…", "।", "॥", "፡", "።", "፣", "፤", "፥", "፦", "፧", "፨", "ฯ", "ๆ", "฿"]
    prefix_tokens.extend(extra_punct)

    # Reuse Phase 2 core builder for English + Romanized Indic subwords, then merge cleanly
    base_core = build_core_vocabulary(
        english_train_sentences=english_train,
        indic_train_corpora=indic_brahmic_train,
        core_vocab_size=core_vocab_size,
    )

    merged: List[str] = []
    seen: Set[str] = set()
    for tok in prefix_tokens + base_core:
        if tok and tok not in seen and len(merged) < core_vocab_size:
            seen.add(tok)
            merged.append(tok)

    return merged[:core_vocab_size]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 21-Language Extended SPARSE-INDIC (FW-4)")
    parser.add_argument("--bank-size", type=int, default=8192)
    parser.add_argument("--core-size", type=int, default=32000)
    args = parser.parse_args()

    EXT_BANKS_DIR.mkdir(parents=True, exist_ok=True)
    langs_cfg = load_extended_languages_config()
    non_eng_langs = [l for l in langs_cfg.keys() if l != "eng_Latn"]

    print(f"=== FW-4: Building Extended SPARSE-INDIC across {len(non_eng_langs)} non-English languages ===")
    eng_train = get_strict_train_corpus("eng_Latn")

    train_corpora: Dict[str, List[str]] = {}
    brahmic_corpora: Dict[str, List[str]] = {}
    for lang in non_eng_langs:
        corpus = get_strict_train_corpus(lang)
        train_corpora[lang] = corpus
        if langs_cfg[lang].get("is_brahmic") and langs_cfg[lang].get("is_indic"):
            brahmic_corpora[lang] = corpus

    core_vocab = build_extended_core_vocabulary(
        english_train=eng_train,
        indic_brahmic_train=brahmic_corpora,
        all_lang_codes=non_eng_langs,
        core_vocab_size=args.core_size,
    )

    trainer = ExtendedScaffoldBPETrainer(
        bank_size=args.bank_size,
        scaffold_threshold_tau=4,
        high_pmi_stem_slots=3200,
    )

    banks: Dict[str, LanguageBank] = {}
    for lang in non_eng_langs:
        t0 = time.time()
        corpus = train_corpora[lang]
        bank = trainer.train(corpus, lang_code=lang)
        bank.save(EXT_BANKS_DIR / f"{lang}.json")
        banks[lang] = bank
        print(
            f"  {lang:10s} ({langs_cfg[lang]['script']:12s}): {len(bank.vocab)} tokens | "
            f"Pruned scaffolds: {bank.pruned_scaffold_count:4d} | Train docs: {len(corpus):5d} | "
            f"Time: {time.time() - t0:.1f}s"
        )

    tokenizer = ExtendedSparseIndicTokenizer(core_vocab=core_vocab, banks=banks)
    with open(EXT_CORE_PATH, "w", encoding="utf-8") as f:
        json.dump(core_vocab, f, ensure_ascii=False)

    active_vocab = len(core_vocab) + args.bank_size
    flop_reduction = (1.0 - active_vocab / tokenizer.total_vocab_size) * 100.0
    meta = {
        "core_vocab_size": len(core_vocab),
        "num_banks": len(banks),
        "bank_size": args.bank_size,
        "total_vocab_size": tokenizer.total_vocab_size,
        "active_vocab_size": active_vocab,
        "flop_reduction_pct": round(flop_reduction, 2),
        "bank_offsets": tokenizer.bank_offsets,
        "languages": non_eng_langs,
    }
    with open(EXT_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"\n=== Extended SPARSE-INDIC Built ===\n"
        f"Total Vocab: {tokenizer.total_vocab_size:,} | Active Vocab: {active_vocab:,} | "
        f"FLOP Reduction: {flop_reduction:.2f}%"
    )


if __name__ == "__main__":
    main()
