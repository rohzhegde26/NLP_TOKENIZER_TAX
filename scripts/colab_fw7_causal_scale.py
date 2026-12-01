"""FW-7 (Colab A100): Multi-Scale Causal Belebele Disentanglement (0.5B -> 14B) + Generative Output-Fertility Tax."""
from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.loader import get_belebele_data, get_flores_sentences
from src.audit.causal_belebele import format_belebele_prompt, truncate_text_to_tokens

TABLES_DIR = REPO_ROOT / "results" / "tables"

SCALING_MODELS = [
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", 0.5),
    ("Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct", 3.0),
    ("Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", 7.0),
    ("Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-14B-Instruct", 14.0),
    ("Qwen3-4B", "Qwen/Qwen3-4B", 4.0),
]

TARGET_LANGS = [
    "eng_Latn", "hin_Deva", "mar_Deva", "npi_Deva", "ben_Beng", "asm_Beng",
    "guj_Gujr", "pan_Guru", "ory_Orya", "tam_Taml", "tel_Telu", "kan_Knda", "mal_Mlym",
    "urd_Arab", "snd_Arab",
]

BUDGETS = [96, 192]


def paired_item_bootstrap(
    correct_a: List[int],
    correct_b: List[int],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact per-item paired bootstrap for (Acc_B - Acc_A) in percentage points."""
    a = np.array(correct_a, dtype=np.float64) * 100.0
    b = np.array(correct_b, dtype=np.float64) * 100.0
    diffs = b - a
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "mean_diff": round(float(diffs.mean()), 3),
        "ci_lower": round(float(np.percentile(boot_means, 2.5)), 3),
        "ci_upper": round(float(np.percentile(boot_means, 97.5)), 3),
        "p_value": round(float(np.mean(boot_means <= 0.0)), 4),
    }


def compute_model_parity_map(tokenizer, langs: List[str]) -> Dict[str, float]:
    """Measure exact FLORES-200 devtest parity ratio P_L for this model's tokenizer."""
    eng_sents = get_flores_sentences("eng_Latn", "devtest")[:250]
    eng_lens = [max(1, len(tokenizer.encode(s, add_special_tokens=False))) for s in eng_sents]
    pmap = {"eng_Latn": 1.0}
    for lang in langs:
        if lang == "eng_Latn":
            continue
        sents = get_flores_sentences(lang, "devtest")[:250]
        ratios = [
            max(1, len(tokenizer.encode(s, add_special_tokens=False))) / eng_lens[i]
            for i, s in enumerate(sents)
        ]
        pmap[lang] = float(np.mean(ratios))
    return pmap


@torch.no_grad()
def evaluate_mc_prompts(
    model,
    tokenizer,
    choice_ids: List[int],
    prompts: List[str],
    batch_size: int = 16,
) -> List[int]:
    """Evaluate MC prompts using left-padded last-token hidden state projection (exact + OOM-free)."""
    preds: List[int] = []
    device = next(model.parameters()).device
    for idx in range(0, len(prompts), batch_size):
        batch_texts = prompts[idx : idx + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(device)
        hidden = model.model(**enc).last_hidden_state[:, -1, :]
        last_logits = model.lm_head(hidden)
        choice_tensor = last_logits[:, choice_ids]
        preds.extend((torch.argmax(choice_tensor, dim=-1) + 1).tolist())
    return preds


def extract_choice_from_generation(text: str) -> int:
    """Extract final multiple-choice option (1..4) from free-form generative CoT response."""
    m_list = re.findall(r"(?:answer|option|choice|\()\s*[:\s\(]*([1-4])\b", text, flags=re.IGNORECASE)
    if m_list:
        return int(m_list[-1])
    digits = re.findall(r"\b([1-4])\b", text)
    if digits:
        return int(digits[-1])
    return -1


@torch.no_grad()
def run_generative_output_tax(
    model,
    tokenizer,
    belebele_by_lang: Dict[str, List[Dict]],
    parity_map: Dict[str, float],
    base_max_new_tokens: int = 64,
    sample_limit: int = 30,
) -> pd.DataFrame:
    """Part 2: Chat-formatted Generative CoT Output-Fertility Tax with natural EOS termination."""
    print(f"\n=== FW-7 Part 2: Generative Output-Fertility & CoT Tax (base_cap={base_max_new_tokens}, N={sample_limit}/lang) ===")
    device = next(model.parameters()).device
    gen_langs = [l for l in TARGET_LANGS if l in belebele_by_lang][:13]
    rows: List[Dict] = []

    for lang in gen_langs:
        items = belebele_by_lang[lang][:sample_limit]
        parity = max(1.0, parity_map.get(lang, 1.0))
        scaled_cap = min(384, int(math.ceil(base_max_new_tokens * parity)))

        prompts = []
        golds = []
        for item in items:
            golds.append(int(item["correct_answer_num"]))
            user_msg = (
                f"Read the passage and give a brief 1-sentence reasoning in the SAME language as the passage, "
                f"then end immediately with 'Final Answer: (X)' where X is 1, 2, 3, or 4.\n\n"
                f"Passage: {item['flores_passage']}\n\n"
                f"Question: {item['question']}\n"
                f"(1) {item['mc_answer1']}\n(2) {item['mc_answer2']}\n"
                f"(3) {item['mc_answer3']}\n(4) {item['mc_answer4']}"
            )
            if hasattr(tokenizer, "apply_chat_template"):
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                formatted = user_msg + "\n\nReasoning:"
            prompts.append(formatted)

        def eval_cap(cap_tokens: int) -> Tuple[float, float, float, float]:
            correct = 0
            truncated = 0
            tok_counts = []
            latencies = []
            batch_sz = 10
            eos_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
            if hasattr(model.config, "eos_token_id"):
                cfg_eos = model.config.eos_token_id
                if isinstance(cfg_eos, list):
                    eos_ids.update(cfg_eos)
                elif cfg_eos is not None:
                    eos_ids.add(cfg_eos)

            for i in range(0, len(prompts), batch_sz):
                batch = prompts[i : i + batch_sz]
                b_golds = golds[i : i + batch_sz]
                enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
                inp_len = enc["input_ids"].shape[1]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=cap_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                per_sample_s = elapsed / len(batch)

                for b_idx in range(len(batch)):
                    gen_list = out_ids[b_idx, inp_len:].tolist()
                    eos_pos = next((pos for pos, tid in enumerate(gen_list) if tid in eos_ids), None)
                    if eos_pos is not None:
                        n_gen = eos_pos + 1
                        hit_eos = True
                    else:
                        n_gen = len(gen_list)
                        hit_eos = False
                    if not hit_eos and n_gen >= cap_tokens:
                        truncated += 1
                    tok_counts.append(n_gen)
                    latencies.append(per_sample_s)
                    gen_text = tokenizer.decode(gen_list[:n_gen], skip_special_tokens=True)
                    if extract_choice_from_generation(gen_text) == b_golds[b_idx]:
                        correct += 1

            n = max(1, len(prompts))
            return (
                (correct / n) * 100.0,
                (truncated / n) * 100.0,
                float(np.mean(tok_counts)),
                float(np.mean(latencies)),
            )

        acc_eq, trunc_eq, toks_eq, lat_eq = eval_cap(base_max_new_tokens)
        acc_sc, trunc_sc, toks_sc, lat_sc = eval_cap(scaled_cap)

        rows.append({
            "language": lang,
            "parity_ratio": round(parity, 3),
            "equal_cap_tokens": base_max_new_tokens,
            "scaled_cap_tokens": scaled_cap,
            "acc_equal_cap_pct": round(acc_eq, 2),
            "acc_scaled_cap_pct": round(acc_sc, 2),
            "delta_cot_acc_pct": round(acc_sc - acc_eq, 2),
            "truncation_rate_equal_cap_pct": round(trunc_eq, 2),
            "truncation_rate_scaled_cap_pct": round(trunc_sc, 2),
            "mean_gen_tokens_equal_cap": round(toks_eq, 1),
            "mean_gen_tokens_scaled_cap": round(toks_sc, 1),
            "mean_latency_s_equal_cap": round(lat_eq, 3),
            "mean_latency_s_scaled_cap": round(lat_sc, 3),
            "sample_count": len(prompts),
        })
        print(
            f"  {lang:10s} (P={parity:.2f}x): EqCap({base_max_new_tokens}) Acc={acc_eq:5.1f}% Trunc={trunc_eq:5.1f}% | "
            f"ScaledCap({scaled_cap:3d}) Acc={acc_sc:5.1f}% Trunc={trunc_sc:5.1f}% | "
            f"Delta={acc_sc - acc_eq:+5.1f}% | Lat={lat_sc:.2f}s"
        )

    return pd.DataFrame(rows)


def merge_and_save_csv(new_df: pd.DataFrame, path: Path, key_cols: List[str]) -> pd.DataFrame:
    if path.exists():
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=key_cols, keep="last")
    else:
        combined = new_df
    combined.to_csv(path, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="FW-7 Multi-Scale Causal Audit on A100")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model short names to run")
    parser.add_argument("--mc-limit", type=int, default=150)
    parser.add_argument("--gen-limit", type=int, default=30)
    parser.add_argument("--run-gen", action="store_true", help="Run Part 2 Generative Output-Fertility Tax on Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU required for FW-7 A100 experiment!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"=== FW-7 on {gpu_name} ({vram_gb:.1f} GB VRAM) | mc_limit={args.mc_limit} | gen_limit={args.gen_limit} ===")

    selected_names = set(args.models.split(",")) if args.models else None
    models_to_run = [m for m in SCALING_MODELS if selected_names is None or m[0] in selected_names]

    belebele_by_lang: Dict[str, List[Dict]] = {}
    for lang in TARGET_LANGS:
        try:
            belebele_by_lang[lang] = get_belebele_data(lang)
        except Exception as e:
            print(f"  Warning: Could not load Belebele for {lang}: {e}")

    active_langs = [l for l in TARGET_LANGS if l in belebele_by_lang]

    for short_name, model_id, params_b in models_to_run:
        print(f"\n==================== Evaluating {short_name} ({model_id}) ====================")
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        if params_b >= 14.0 and vram_gb < 32.0:
            from transformers import BitsAndBytesConfig
            print(f"  Using 4-bit NF4 quantization for {short_name} on {vram_gb:.1f} GB GPU")
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=qcfg,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
        model.eval()

        choice_ids = [tokenizer(str(i), add_special_tokens=False).input_ids[-1] for i in range(1, 5)]
        parity_map = compute_model_parity_map(tokenizer, active_langs)
        if vram_gb < 32.0 and params_b >= 7.0:
            batch_sz = 8
        elif params_b >= 14.0 and vram_gb < 48.0:
            batch_sz = 6
        else:
            batch_sz = 16

        model_rows: List[Dict] = []
        model_summary_rows: List[Dict] = []

        for budget in BUDGETS:
            indic_correct_a: List[int] = []
            indic_correct_b: List[int] = []
            eng_acc_b = 0.0

            for lang in active_langs:
                items = belebele_by_lang[lang][: args.mc_limit]
                parity = max(0.9, parity_map.get(lang, 1.0))
                scaled_budget = int(math.ceil(budget * parity))

                prompts_a, prompts_b, golds = [], [], []
                for item in items:
                    golds.append(int(item["correct_answer_num"]))
                    passage = item["flores_passage"]
                    q = item["question"]
                    opts = [item["mc_answer1"], item["mc_answer2"], item["mc_answer3"], item["mc_answer4"]]
                    prompts_a.append(format_belebele_prompt(truncate_text_to_tokens(passage, tokenizer, budget), q, opts))
                    prompts_b.append(format_belebele_prompt(truncate_text_to_tokens(passage, tokenizer, scaled_budget), q, opts))

                preds_a = evaluate_mc_prompts(model, tokenizer, choice_ids, prompts_a, batch_size=batch_sz)
                preds_b = evaluate_mc_prompts(model, tokenizer, choice_ids, prompts_b, batch_size=batch_sz)

                corr_a = [1 if p == g else 0 for p, g in zip(preds_a, golds)]
                corr_b = [1 if p == g else 0 for p, g in zip(preds_b, golds)]
                acc_a = float(np.mean(corr_a)) * 100.0
                acc_b = float(np.mean(corr_b)) * 100.0

                if lang == "eng_Latn":
                    eng_acc_b = acc_b
                else:
                    indic_correct_a.extend(corr_a)
                    indic_correct_b.extend(corr_b)

                model_rows.append({
                    "model": short_name,
                    "model_id": model_id,
                    "params_b": params_b,
                    "fixed_budget": budget,
                    "language": lang,
                    "parity_ratio": round(parity, 3),
                    "scaled_budget": scaled_budget,
                    "acc_equal_token_pct": round(acc_a, 2),
                    "acc_equal_content_pct": round(acc_b, 2),
                    "delta_truncation_pct": round(acc_b - acc_a, 2),
                    "sample_count": len(golds),
                })

            boot = paired_item_bootstrap(indic_correct_a, indic_correct_b, n_boot=5000)
            mean_a = float(np.mean(indic_correct_a)) * 100.0
            mean_b = float(np.mean(indic_correct_b)) * 100.0
            model_summary_rows.append({
                "model": short_name,
                "params_b": params_b,
                "fixed_budget": budget,
                "mean_indic_parity": round(float(np.mean([v for k, v in parity_map.items() if k != "eng_Latn"])), 3),
                "eng_acc_pct": round(eng_acc_b, 2),
                "indic_acc_equal_token_pct": round(mean_a, 2),
                "indic_acc_equal_content_pct": round(mean_b, 2),
                "delta_truncation_pct": boot["mean_diff"],
                "ci_lower_pct": boot["ci_lower"],
                "ci_upper_pct": boot["ci_upper"],
                "p_value": boot["p_value"],
                "total_indic_items": len(indic_correct_a),
            })
            print(
                f"  [{short_name} | B={budget}] Eng={eng_acc_b:.1f}% | Indic EqTok={mean_a:.2f}% -> EqCont={mean_b:.2f}% | "
                f"Delta={boot['mean_diff']:+.2f}% 95%CI=[{boot['ci_lower']}, {boot['ci_upper']}] (p={boot['p_value']})"
            )

        merge_and_save_csv(
            pd.DataFrame(model_rows),
            TABLES_DIR / "fw7_causal_scaling.csv",
            key_cols=["model", "fixed_budget", "language"],
        )
        full_sum = merge_and_save_csv(
            pd.DataFrame(model_summary_rows),
            TABLES_DIR / "fw7_causal_scaling_summary.csv",
            key_cols=["model", "fixed_budget"],
        )

        if args.run_gen and short_name == "Qwen2.5-7B-Instruct":
            gen_df = run_generative_output_tax(
                model=model,
                tokenizer=tokenizer,
                belebele_by_lang=belebele_by_lang,
                parity_map=parity_map,
                base_max_new_tokens=64,
                sample_limit=args.gen_limit,
            )
            gen_df.to_csv(TABLES_DIR / "fw7_generative_output_tax.csv", index=False)
            print(f"Saved {TABLES_DIR / 'fw7_generative_output_tax.csv'}")

        print(f"  Finished {short_name} in {(time.time() - t0)/60.0:.1f} min")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if (TABLES_DIR / "fw7_causal_scaling_summary.csv").exists():
        print("\n=== Current FW-7 Summary ===")
        print(pd.read_csv(TABLES_DIR / "fw7_causal_scaling_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
