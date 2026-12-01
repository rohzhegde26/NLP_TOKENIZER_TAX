"""FW-2 Evaluator: Benchmark LearnedMultilingualRouter vs Heuristic TwoTierActivationRouter."""
from __future__ import annotations

import collections
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import torch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.loader import get_belebele_data, get_code_mix_probes, get_flores_sentences
from src.sparse_indic.extended_tokenizer import ExtendedSparseIndicTokenizer
from src.sparse_indic.learned_router import (
    LearnedMultilingualRouter,
    SHARED_SCRIPT_CLUSTERS,
    SHARED_SCRIPT_DEFAULT,
)
from src.sparse_indic.router import LANGUAGE_KEYWORDS, TwoTierActivationRouter
from src.sparse_indic.sparse_lm_head import SparseLanguageRoutedLMHead

EXT_CORE_PATH = REPO_ROOT / "data" / "core_vocab_extended.json"
EXT_BANKS_DIR = REPO_ROOT / "data" / "sparse_indic_extended_banks"
ROUTER_MODEL_PATH = REPO_ROOT / "data" / "learned_router_model.json"
TABLES_DIR = REPO_ROOT / "results" / "tables"


def strip_baseline_keywords(text: str) -> str:
    """Remove all static keywords used by heuristic TwoTierActivationRouter to test generalization."""
    all_kws = {kw.lower() for kws in LANGUAGE_KEYWORDS.values() for kw in kws}
    tokens = text.split()
    kept = [t for t in tokens if re.sub(r"[^a-zA-Z]", "", t).lower() not in all_kws]
    return " ".join(kept)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tok = ExtendedSparseIndicTokenizer.load_from_dir(EXT_CORE_PATH, EXT_BANKS_DIR)
    all_langs = sorted(tok.banks.keys())

    # 1. Gather strictly held-out training split (FLORES dev only!)
    print("=== FW-2: Training LearnedMultilingualRouter strictly on FLORES dev ===")
    train_corpora = {lang: get_flores_sentences(lang, "dev") for lang in all_langs}
    eng_train = get_flores_sentences("eng_Latn", "dev")

    learned_router = LearnedMultilingualRouter.train_from_corpora(
        core_vocab_size=len(tok.core_vocab),
        bank_offsets=tok.bank_offsets,
        train_corpora=train_corpora,
        english_train=eng_train,
        bank_size=8192,
        romanized_llr_threshold=0.35,
    )
    learned_router.save_model(ROUTER_MODEL_PATH)
    print(f"Saved trained router model to {ROUTER_MODEL_PATH}")

    baseline_router = TwoTierActivationRouter(
        core_vocab_size=len(tok.core_vocab),
        bank_offsets=tok.bank_offsets,
        bank_size=8192,
    )

    # 2. Shared-Script Disambiguation on FULL FLORES-200 devtest (11 languages x 1,012 = 11,132 sentences)
    print("\n=== Evaluating Shared-Script Disambiguation (11,132 FLORES devtest sentences) ===")
    benchmark_rows: List[Dict] = []
    confusion_rows: List[Dict] = []
    latencies_ms: List[float] = []

    for script_code, cluster_langs in SHARED_SCRIPT_CLUSTERS.items():
        for true_lang in cluster_langs:
            sents = get_flores_sentences(true_lang, "devtest")
            base_correct = 0
            learned_correct = 0
            conf_ctr = collections.Counter()

            for s in sents:
                _, det_base, _ = baseline_router.route_prompt(s)
                if true_lang in det_base:
                    base_correct += 1

                _, det_learned, lat_ms = learned_router.route_prompt(s)
                latencies_ms.append(lat_ms)
                pred_lang = next(iter(det_learned)) if det_learned else "NONE"
                conf_ctr[pred_lang] += 1
                if true_lang in det_learned:
                    learned_correct += 1

            base_acc = (base_correct / len(sents)) * 100.0
            learned_acc = (learned_correct / len(sents)) * 100.0
            benchmark_rows.append({
                "cluster": script_code,
                "language": true_lang,
                "n_sentences": len(sents),
                "baseline_heuristic_acc_pct": round(base_acc, 2),
                "learned_router_acc_pct": round(learned_acc, 2),
                "delta_acc_pct": round(learned_acc - base_acc, 2),
            })
            for pred_l, cnt in sorted(conf_ctr.items()):
                confusion_rows.append({
                    "cluster": script_code,
                    "true_lang": true_lang,
                    "pred_lang": pred_l,
                    "count": cnt,
                })
            print(
                f"  [{script_code}] {true_lang:10s}: Heuristic={base_acc:6.2f}% -> Learned={learned_acc:6.2f}% "
                f"(+{learned_acc - base_acc:.2f}%)"
            )

    # 3. Pure English False-Positive Rate (FLORES devtest 1,012 + English Belebele 900)
    print("\n=== Evaluating Pure English False-Positive Rate ===")
    eng_flores = get_flores_sentences("eng_Latn", "devtest")
    eng_bel = [r["flores_passage"] + " " + r["question"] for r in get_belebele_data("eng_Latn")]

    fp_flores_learned = sum(1 for s in eng_flores if len(learned_router.detect_languages(s)) > 0)
    fp_bel_learned = sum(1 for s in eng_bel if len(learned_router.detect_languages(s)) > 0)
    fp_flores_base = sum(1 for s in eng_flores if len(baseline_router.detect_languages(s)) > 0)
    fp_bel_base = sum(1 for s in eng_bel if len(baseline_router.detect_languages(s)) > 0)

    print(
        f"  English FLORES devtest FP: Heuristic={fp_flores_base}/{len(eng_flores)} ({fp_flores_base/len(eng_flores)*100:.2f}%) | "
        f"Learned={fp_flores_learned}/{len(eng_flores)} ({fp_flores_learned/len(eng_flores)*100:.2f}%)"
    )
    print(
        f"  English Belebele FP:       Heuristic={fp_bel_base}/{len(eng_bel)} ({fp_bel_base/len(eng_bel)*100:.2f}%) | "
        f"Learned={fp_bel_learned}/{len(eng_bel)} ({fp_bel_learned/len(eng_bel)*100:.2f}%)"
    )

    # 4. Romanized Code-Mix Recall (Full vs Keywords-Stripped)
    print("\n=== Evaluating Romanized Code-Mix Recall (Full vs Keywords-Stripped) ===")
    probes = get_code_mix_probes()["code_mix_pairs"]
    base_full_hit, learned_full_hit = 0, 0
    base_stripped_hit, learned_stripped_hit = 0, 0
    for item in probes:
        lang = item["language"]
        rom = item["romanized"]
        rom_stripped = strip_baseline_keywords(rom)
        if lang in baseline_router.detect_languages(rom):
            base_full_hit += 1
        if lang in learned_router.detect_languages(rom):
            learned_full_hit += 1
        if lang in baseline_router.detect_languages(rom_stripped):
            base_stripped_hit += 1
        if lang in learned_router.detect_languages(rom_stripped):
            learned_stripped_hit += 1

    print(
        f"  Full Romanized Probes ({len(probes)}):     Heuristic={base_full_hit}/{len(probes)} ({base_full_hit/len(probes)*100:.1f}%) | "
        f"Learned={learned_full_hit}/{len(probes)} ({learned_full_hit/len(probes)*100:.1f}%)"
    )
    print(
        f"  Keywords-Stripped Probes ({len(probes)}):  Heuristic={base_stripped_hit}/{len(probes)} ({base_stripped_hit/len(probes)*100:.1f}%) | "
        f"Learned={learned_stripped_hit}/{len(probes)} ({learned_stripped_hit/len(probes)*100:.1f}%)"
    )

    # 5. Downstream Tokenization Parity Cost of Misrouting (Default Script Bank vs Properly Routed Native Bank)
    print("\n=== Evaluating Downstream Parity Impact of Shared-Script Misrouting ===")
    space_id = tok.core_to_id.get(" ", 7)
    eng_counts = [max(1, len([t for t in tok.encode(s, None) if t != space_id])) for s in eng_flores]
    misroute_rows: List[Dict] = []

    for script_code, cluster_langs in SHARED_SCRIPT_CLUSTERS.items():
        default_lang = SHARED_SCRIPT_DEFAULT[script_code]
        for lang in cluster_langs:
            if lang == default_lang:
                continue
            sents = get_flores_sentences(lang, "devtest")
            p_misrouted = float(np.mean([
                max(1, len([t for t in tok.encode(s, default_lang) if t != space_id])) / eng_counts[i]
                for i, s in enumerate(sents)
            ]))
            p_native = float(np.mean([
                max(1, len([t for t in tok.encode(s, lang) if t != space_id])) / eng_counts[i]
                for i, s in enumerate(sents)
            ]))
            parity_saved = p_misrouted - p_native
            misroute_rows.append({
                "cluster": script_code,
                "language": lang,
                "misrouted_bank": default_lang,
                "parity_if_misrouted": round(p_misrouted, 4),
                "parity_if_properly_routed": round(p_native, 4),
                "parity_tax_eliminated": round(parity_saved, 4),
                "token_reduction_pct": round((1.0 - p_native / p_misrouted) * 100.0, 2),
            })
            print(
                f"  {lang:10s} (misrouted->{default_lang}): P_L={p_misrouted:.3f}x -> Properly routed P_L={p_native:.3f}x "
                f"(-{(1.0 - p_native / p_misrouted)*100:.1f}% tokens)"
            )

    # 6. Dynamic <SWITCH:lang> Sentinel Benchmark
    lm_head = SparseLanguageRoutedLMHead(d_model=1536, total_vocab_size=tok.total_vocab_size)
    active_idx, det, _ = learned_router.route_prompt("Explain quantum computing in simple terms.")
    lm_head.bind_active_indices(active_idx)
    updated_idx, switch_ms = learned_router.apply_sentinel_switch("<SWITCH:tam_Taml>", lm_head, active_idx)
    tam_off = tok.bank_offsets["tam_Taml"]
    allowed = set(range(len(tok.core_vocab))) | set(range(tam_off, tam_off + 8192))
    leak_count = sum(1 for i in updated_idx if i not in allowed)

    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    p99_ms = float(np.percentile(latencies_ms, 99))
    print(
        f"\nRouting Latency (11,132 queries): p50={p50_ms:.3f}ms | p95={p95_ms:.3f}ms | p99={p99_ms:.3f}ms\n"
        f"Sentinel <SWITCH:tam_Taml> Swap Latency: {switch_ms:.3f}ms | Out-of-Script Leakage: {leak_count}"
    )

    # Save CSVs
    bench_df = pd.DataFrame(benchmark_rows)
    bench_df["p50_latency_ms"] = round(p50_ms, 4)
    bench_df["p95_latency_ms"] = round(p95_ms, 4)
    bench_df["eng_flores_fp_pct"] = round(fp_flores_learned / len(eng_flores) * 100.0, 3)
    bench_df["eng_belebele_fp_pct"] = round(fp_bel_learned / len(eng_bel) * 100.0, 3)
    bench_df["codemix_stripped_recall_pct"] = round(learned_stripped_hit / len(probes) * 100.0, 2)
    bench_df["codemix_stripped_heuristic_pct"] = round(base_stripped_hit / len(probes) * 100.0, 2)

    bench_df.to_csv(TABLES_DIR / "fw2_router_benchmark.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(TABLES_DIR / "fw2_router_confusion.csv", index=False)
    pd.DataFrame(misroute_rows).to_csv(TABLES_DIR / "fw2_misrouting_parity_impact.csv", index=False)
    print(f"\nSaved FW-2 tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
