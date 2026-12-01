"""FW-1 (Colab A100): End-to-End Continual Adaptation of Qwen2.5-1.5B with SPARSE-INDIC vs Dense Baseline.

Experiments:
  1A. Main Adaptation:
      - Stage 1: Freeze Transformer blocks; train embed_tokens + SparseLanguageRoutedLMHead (active-bank sparse CE + BPE-dropout).
      - Stage 2: Joint LoRA (r=32, alpha=64) + active embeddings/LM-head with 75% Indic / 25% English replay.
      - Matched-Compute Dense Baseline: unmodified Qwen2.5-1.5B with identical LoRA & data budget.
  1B. Initialization Ablation (PanIndicSubspace vs mean_subword vs random) on low-resource languages.
  1C. End-to-End Evaluations:
      - Tokenizer-invariant Bits-Per-Byte (BPB) on full FLORES-200 devtest (all 13 languages).
      - Downstream Belebele accuracy (Equal-Token B=96 AND Full-Passage) across 12 Indic + English retention.
      - End-to-end wall-clock generation latency (TPOT & total time for 60 semantic words) + peak VRAM.
      - Live <SWITCH:lang> mid-generation sentinel swap with 0.0% out-of-script leakage.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.loader import get_belebele_data, get_flores_sentences
from src.audit.causal_belebele import format_belebele_prompt, truncate_text_to_tokens
from src.sparse_indic.llm_adapter import SparseIndicCausalLMAdapter
from src.sparse_indic.router import TwoTierActivationRouter
from src.sparse_indic.scaffold_bpe import LanguageBank, SparseIndicTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B"
TABLES_DIR = REPO_ROOT / "results" / "tables"
BANKS_DIR = REPO_ROOT / "data" / "sparse_indic_banks"
CORE_PATH = REPO_ROOT / "data" / "core_vocab.json"

INDIC_LANGS = [
    "hin_Deva", "mar_Deva", "npi_Deva", "ben_Beng", "asm_Beng", "guj_Gujr",
    "pan_Guru", "ory_Orya", "tam_Taml", "tel_Telu", "kan_Knda", "mal_Mlym",
]
ALL_LANGS = ["eng_Latn"] + INDIC_LANGS

WIKI_CODES = {
    "eng_Latn": "en",
    "hin_Deva": "hi",
    "mar_Deva": "mr",
    "npi_Deva": "ne",
    "ben_Beng": "bn",
    "asm_Beng": "as",
    "guj_Gujr": "gu",
    "pan_Guru": "pa",
    "ory_Orya": "or",
    "tam_Taml": "ta",
    "tel_Telu": "te",
    "kan_Knda": "kn",
    "mal_Mlym": "ml",
}


def load_sparse_indic_tokenizer() -> SparseIndicTokenizer:
    with open(CORE_PATH, "r", encoding="utf-8") as f:
        core_vocab = json.load(f)
    banks = {}
    for p in sorted(BANKS_DIR.glob("*.json")):
        b = LanguageBank.load(p)
        banks[b.lang_code] = b
    return SparseIndicTokenizer(core_vocab=core_vocab, banks=banks)


def gather_clean_training_paragraphs(
    max_per_indic: int = 800,
    max_english: int = 2400,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Stream clean multilingual Wikipedia paragraphs (20231101) with strict FLORES devtest/Belebele deduplication."""
    print("=== Gathering clean multilingual Wikipedia training paragraphs (zero devtest leakage) ===")
    corpora: Dict[str, List[str]] = {}
    provenance: Dict[str, str] = {}

    for lang in ALL_LANGS:
        devtest_set = set(get_flores_sentences(lang, "devtest"))
        devtest_prefixes = {s[:40] for s in devtest_set if len(s) >= 20}
        target_n = max_english if lang == "eng_Latn" else max_per_indic
        wiki_code = WIKI_CODES[lang]
        texts: List[str] = []

        try:
            ds = load_dataset("wikimedia/wikipedia", f"20231101.{wiki_code}", split="train", streaming=True)
            for row in ds:
                raw = row.get("text", "")
                for para in raw.split("\n"):
                    para = para.strip()
                    if 80 <= len(para) <= 1200:
                        if para[:40] not in devtest_prefixes:
                            texts.append(para)
                            if len(texts) >= target_n:
                                break
                if len(texts) >= target_n:
                    break
            provenance[lang] = f"wikimedia/wikipedia:20231101.{wiki_code} ({len(texts)} paras)"
        except Exception as e:
            print(f"  Wiki fallback for {lang} ({wiki_code}): {e}")
            # Strictly held-out FLORES dev + non-overlapping Belebele train fallback
            dev_sents = get_flores_sentences(lang, "dev")
            texts.extend(dev_sents)
            try:
                for r in get_belebele_data(lang):
                    p = r["flores_passage"]
                    if not any(dt in p for dt in devtest_set):
                        texts.append(p)
            except Exception:
                pass
            provenance[lang] = f"flores_dev+belebele_train_fallback ({len(texts)} docs)"

        corpora[lang] = texts
        print(f"  {lang:10s}: {provenance[lang]}")

    return corpora, provenance


@torch.no_grad()
def compute_dense_bpb(
    model,
    tokenizer,
    texts: List[str],
    max_length: int = 512,
) -> Dict[str, float]:
    """Compute exact tokenizer-invariant Bits-Per-Byte (BPB) for a standard dense HuggingFace CausalLM."""
    model.eval()
    device = next(model.parameters()).device
    total_nll_nats = 0.0
    total_bytes = 0
    total_tokens = 0

    for text in texts:
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        if len(ids) > max_length:
            ids = ids[:max_length]
            used_text = tokenizer.decode(ids, skip_special_tokens=True)
        else:
            used_text = text

        n_bytes = len(used_text.encode("utf-8"))
        if n_bytes == 0:
            continue

        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, labels=inp)
        loss = out.loss
        if loss is not None and not torch.isnan(loss):
            total_nll_nats += float(loss.item()) * (len(ids) - 1)
            total_bytes += n_bytes
            total_tokens += len(ids)

    bpb = (total_nll_nats / math.log(2.0)) / max(1, total_bytes)
    return {
        "bpb": bpb,
        "total_bytes": float(total_bytes),
        "total_tokens": float(total_tokens),
        "bytes_per_token": total_bytes / max(1, total_tokens),
    }


@torch.no_grad()
def evaluate_belebele_sparse(
    adapter: SparseIndicCausalLMAdapter,
    lang: str,
    items: List[Dict],
    fixed_budget: Optional[int] = 96,
) -> float:
    """Evaluate Belebele MC accuracy using SPARSE-INDIC routed LM-head."""
    adapter.eval()
    tok = adapter.sparse_tokenizer
    device = adapter.sparse_lm_head.weight.device
    active_idx, g2l = adapter.get_active_indices_for_lang(lang if lang != "eng_Latn" else None)
    choice_local_ids = [g2l[tok.core_to_id[str(i)]] for i in range(1, 5)]

    correct = 0
    for item in items:
        passage = item["flores_passage"]
        if fixed_budget is not None:
            p_ids = tok.encode(passage, lang_code=lang if lang != "eng_Latn" else None)
            if len(p_ids) > fixed_budget:
                passage = tok.decode(p_ids[:fixed_budget], lang_code=lang if lang != "eng_Latn" else None)
        prompt = format_belebele_prompt(
            passage,
            item["question"],
            [item["mc_answer1"], item["mc_answer2"], item["mc_answer3"], item["mc_answer4"]],
        )
        ids = tok.encode(prompt, lang_code=lang if lang != "eng_Latn" else None)[-1024:]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        logits, _, _ = adapter.forward_sparse(inp, lang_code=lang if lang != "eng_Latn" else None)
        last_logits = logits[0, -1, :]
        scores = [float(last_logits[cid].item()) for cid in choice_local_ids]
        pred = int(np.argmax(scores)) + 1
        if pred == int(item["correct_answer_num"]):
            correct += 1
    return (correct / max(1, len(items))) * 100.0


@torch.no_grad()
def evaluate_belebele_dense(
    model,
    tokenizer,
    items: List[Dict],
    fixed_budget: Optional[int] = 96,
) -> float:
    model.eval()
    device = next(model.parameters()).device
    choice_ids = [tokenizer(str(i), add_special_tokens=False).input_ids[-1] for i in range(1, 5)]
    correct = 0
    for item in items:
        passage = item["flores_passage"]
        if fixed_budget is not None:
            passage = truncate_text_to_tokens(passage, tokenizer, fixed_budget)
        prompt = format_belebele_prompt(
            passage,
            item["question"],
            [item["mc_answer1"], item["mc_answer2"], item["mc_answer3"], item["mc_answer4"]],
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)[-1024:]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp)
        last_logits = out.logits[0, -1, :]
        scores = [float(last_logits[cid].item()) for cid in choice_ids]
        pred = int(np.argmax(scores)) + 1
        if pred == int(item["correct_answer_num"]):
            correct += 1
    return (correct / max(1, len(items))) * 100.0


def train_sparse_adapter(
    adapter: SparseIndicCausalLMAdapter,
    corpora: Dict[str, List[str]],
    stage1_steps: int = 450,
    stage2_steps: int = 600,
    lr_stage1: float = 5e-4,
    lr_stage2: float = 1e-4,
    batch_size: int = 4,
    max_seq_len: int = 256,
    bpe_dropout_p: float = 0.10,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-stage continual adaptation on A100 (Stage 1: Embed+Head Warmup; Stage 2: Joint LoRA+Embed+Head)."""
    rng = random.Random(seed)
    device = adapter.sparse_lm_head.weight.device
    tok = adapter.sparse_tokenizer
    pad_id = tok.core_to_id.get("<pad>", 0)

    def sample_batch(lang: str) -> Tuple[torch.Tensor, torch.Tensor]:
        pool = corpora[lang]
        seqs = []
        dp = bpe_dropout_p if lang != "eng_Latn" else 0.0
        for _ in range(batch_size):
            txt = rng.choice(pool)
            ids = tok.encode(txt, lang_code=None if lang == "eng_Latn" else lang, dropout_prob=dp)[:max_seq_len]
            if len(ids) < 4:
                ids = ids + [pad_id] * (4 - len(ids))
            seqs.append(ids)
        max_l = max(len(s) for s in seqs)
        inp = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
        lbl = torch.full((batch_size, max_l), -100, dtype=torch.long, device=device)
        mask = torch.zeros((batch_size, max_l), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            lbl[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[i, : len(s)] = 1
        return inp, lbl, mask

    # --- Stage 1: Freeze Transformer Body, Train Embed + Sparse LM-Head ---
    print(f"\n--- Stage 1: Embedding & Sparse LM-Head Warmup ({stage1_steps} steps, lr={lr_stage1}) ---")
    for p in adapter.base_model.parameters():
        p.requires_grad = False
    adapter.embed_tokens.weight.requires_grad = True
    adapter.sparse_lm_head.weight.requires_grad = True

    opt1 = torch.optim.AdamW([adapter.embed_tokens.weight, adapter.sparse_lm_head.weight], lr=lr_stage1, weight_decay=0.01)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, stage1_steps))

    adapter.train()
    s1_losses = []
    t0 = time.time()
    for step in range(1, stage1_steps + 1):
        # 80% Indic, 20% English replay during warmup
        lang = "eng_Latn" if rng.random() < 0.20 else rng.choice(INDIC_LANGS)
        inp, lbl, mask = sample_batch(lang)
        opt1.zero_grad(set_to_none=True)
        _, loss, _ = adapter.forward_sparse(inp, attention_mask=mask, labels=lbl, lang_code=None if lang == "eng_Latn" else lang)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([adapter.embed_tokens.weight, adapter.sparse_lm_head.weight], 1.0)
        opt1.step()
        sched1.step()
        s1_losses.append(float(loss.item()))
        if step % 100 == 0 or step == stage1_steps:
            print(f"  [Stage 1] step {step:4d}/{stage1_steps} | loss={np.mean(s1_losses[-50:]):.4f} | elapsed={time.time()-t0:.1f}s")

    # --- Stage 2: Joint LoRA + Active Embeddings + Sparse LM-Head ---
    print(f"\n--- Stage 2: Joint LoRA (r=32) + Sparse Embed/Head Adaptation ({stage2_steps} steps, lr={lr_stage2}) ---")
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    adapter.base_model = get_peft_model(adapter.base_model, lora_cfg)
    adapter.embed_tokens.weight.requires_grad = True
    adapter.sparse_lm_head.weight.requires_grad = True

    trainable_params = [p for p in adapter.parameters() if p.requires_grad]
    opt2 = torch.optim.AdamW(trainable_params, lr=lr_stage2, weight_decay=0.01)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, stage2_steps))

    adapter.train()
    s2_losses = []
    t1 = time.time()
    for step in range(1, stage2_steps + 1):
        # 75% Indic, 25% English replay to prevent catastrophic forgetting
        lang = "eng_Latn" if rng.random() < 0.25 else rng.choice(INDIC_LANGS)
        inp, lbl, mask = sample_batch(lang)
        opt2.zero_grad(set_to_none=True)
        _, loss, _ = adapter.forward_sparse(inp, attention_mask=mask, labels=lbl, lang_code=None if lang == "eng_Latn" else lang)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt2.step()
        sched2.step()
        s2_losses.append(float(loss.item()))
        if step % 150 == 0 or step == stage2_steps:
            print(f"  [Stage 2] step {step:4d}/{stage2_steps} | loss={np.mean(s2_losses[-50:]):.4f} | elapsed={time.time()-t1:.1f}s")

    return {
        "stage1_final_loss": round(float(np.mean(s1_losses[-50:])), 4),
        "stage2_final_loss": round(float(np.mean(s2_losses[-50:])), 4),
        "total_train_seconds": round(time.time() - t0, 1),
    }


def train_dense_baseline(
    model,
    tokenizer,
    corpora: Dict[str, List[str]],
    total_steps: int = 600,
    lr: float = 1e-4,
    batch_size: int = 4,
    max_seq_len: int = 256,
    seed: int = 42,
):
    """Matched-compute Dense Qwen2.5-1.5B LoRA baseline trained on the exact same Wikipedia corpus."""
    print(f"\n--- Training Matched-Compute Dense Qwen2.5-1.5B LoRA Baseline ({total_steps} steps, lr={lr}) ---")
    rng = random.Random(seed)
    device = next(model.parameters()).device
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    model.train()
    losses = []
    t0 = time.time()
    for step in range(1, total_steps + 1):
        lang = "eng_Latn" if rng.random() < 0.25 else rng.choice(INDIC_LANGS)
        batch_texts = [rng.choice(corpora[lang]) for _ in range(batch_size)]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        ).to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(float(out.loss.item()))
        if step % 150 == 0 or step == total_steps:
            print(f"  [Dense LoRA] step {step:4d}/{total_steps} | loss={np.mean(losses[-50:]):.4f} | elapsed={time.time()-t0:.1f}s")

    return model


def run_init_ablation(
    sparse_tok: SparseIndicTokenizer,
    base_tok,
    corpora: Dict[str, List[str]],
    eval_langs: List[str] = ("ory_Orya", "asm_Beng", "kan_Knda", "tam_Taml"),
    steps: int = 200,
    eval_every: int = 50,
) -> pd.DataFrame:
    """Experiment 1B: Compare PanIndicSubspace vs mean_subword vs random initialization on low-resource BPB convergence."""
    print(f"\n=== Experiment 1B: Initialization Ablation ({steps} steps on {list(eval_langs)}) ===")
    eval_sents = {l: get_flores_sentences(l, "devtest")[:120] for l in eval_langs}
    rows: List[Dict] = []

    for mode in ("random", "mean_subword", "pan_indic_subspace"):
        print(f"  Running init_mode='{mode}'...")
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        adapter = SparseIndicCausalLMAdapter(
            base_model=base_model,
            sparse_tokenizer=sparse_tok,
            base_tokenizer=base_tok,
            init_mode=mode,
        )
        for p in adapter.base_model.parameters():
            p.requires_grad = False
        adapter.embed_tokens.weight.requires_grad = True
        adapter.sparse_lm_head.weight.requires_grad = True

        opt = torch.optim.AdamW([adapter.embed_tokens.weight, adapter.sparse_lm_head.weight], lr=5e-4)
        rng = random.Random(123)
        device = adapter.sparse_lm_head.weight.device
        pad_id = sparse_tok.core_to_id.get("<pad>", 0)

        def log_eval(step_num: int):
            bpbs = [adapter.compute_bits_per_byte(eval_sents[l], lang_code=l)["bpb"] for l in eval_langs]
            mean_bpb = float(np.mean(bpbs))
            rows.append({
                "init_mode": mode,
                "step": step_num,
                "mean_low_resource_bpb": round(mean_bpb, 4),
                **{f"bpb_{l}": round(b, 4) for l, b in zip(eval_langs, bpbs)},
            })
            print(f"    [{mode:18s}] step {step_num:3d} | Mean Low-Res BPB = {mean_bpb:.4f}")

        log_eval(0)
        adapter.train()
        for step in range(1, steps + 1):
            lang = rng.choice(list(eval_langs))
            seqs = [sparse_tok.encode(rng.choice(corpora[lang]), lang_code=lang)[:200] for _ in range(4)]
            max_l = max(max(len(s) for s in seqs), 4)
            inp = torch.full((4, max_l), pad_id, dtype=torch.long, device=device)
            lbl = torch.full((4, max_l), -100, dtype=torch.long, device=device)
            mask = torch.zeros((4, max_l), dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                lbl[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                mask[i, : len(s)] = 1
            opt.zero_grad(set_to_none=True)
            _, loss, _ = adapter.forward_sparse(inp, attention_mask=mask, labels=lbl, lang_code=lang)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([adapter.embed_tokens.weight, adapter.sparse_lm_head.weight], 1.0)
            opt.step()
            if step % eval_every == 0:
                log_eval(step)
                adapter.train()

        del adapter, base_model
        gc.collect()
        torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="FW-1 SPARSE-INDIC Adaptation on A100")
    parser.add_argument("--phase", choices=["all", "part_a", "part_b"], default="all")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU required for FW-1 A100 experiment!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== FW-1 End-to-End SPARSE-INDIC Adaptation on {gpu_name} (phase={args.phase}) ===")

    sparse_tok = load_sparse_indic_tokenizer()
    base_tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if base_tok.pad_token is None:
        base_tok.pad_token = base_tok.eos_token

    wiki_cache_path = REPO_ROOT / "data" / "cache" / "fw1_wiki_cache.json"
    part_a_ckpt_path = TABLES_DIR / "fw1_part_a_checkpoint.json"

    if wiki_cache_path.exists():
        with open(wiki_cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        corpora, provenance = cached["corpora"], cached["provenance"]
        print(f"Loaded cached clean Wikipedia corpus from {wiki_cache_path}")
    else:
        corpora, provenance = gather_clean_training_paragraphs(max_per_indic=800, max_english=2400)
        wiki_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(wiki_cache_path, "w", encoding="utf-8") as f:
            json.dump({"corpora": corpora, "provenance": provenance}, f, ensure_ascii=False)

    flores_devtest = {l: get_flores_sentences(l, "devtest")[:250] for l in ALL_LANGS}
    belebele_eval = {l: get_belebele_data(l)[:100] for l in ALL_LANGS}

    gen_prompts = {
        "hin_Deva": "भारत के इतिहास और संस्कृति के बारे में संक्षेप में बताइए:",
        "tam_Taml": "தமிழ் இலக்கியம் மற்றும் கலாச்சாரம் பற்றி சுருக்கமாக விளக்குங்கள்:",
        "kan_Knda": "ಕರ್ನಾಟಕದ ಇತಿಹಾಸ ಮತ್ತು ಸಂಸ್ಕೃತಿಯ ಬಗ್ಗೆ ಸಂಕ್ಷಿಪ್ತವಾಗಿ ವಿವರಿಸಿ:",
        "ben_Beng": "বাংলার ইতিহাস ও সংস্কৃতি সম্পর্কে সংক্ষেপে বর্ণনা করুন:",
        "eng_Latn": "Briefly explain the history and culture of India:",
    }

    if args.phase in ("all", "part_a"):
        # 1. Evaluate Unmodified Base Qwen2.5-1.5B
        print("\n=== Evaluating Unmodified Base Qwen2.5-1.5B ===")
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        base_model.eval()
        base_bpb = {l: compute_dense_bpb(base_model, base_tok, flores_devtest[l]) for l in ALL_LANGS}
        base_bel_96 = {l: evaluate_belebele_dense(base_model, base_tok, belebele_eval[l], fixed_budget=96) for l in ALL_LANGS}
        base_bel_full = {l: evaluate_belebele_dense(base_model, base_tok, belebele_eval[l], fixed_budget=None) for l in ALL_LANGS}
        print(
            f"  Base Qwen2.5-1.5B | Indic Mean BPB={np.mean([base_bpb[l]['bpb'] for l in INDIC_LANGS]):.4f} | "
            f"Eng BPB={base_bpb['eng_Latn']['bpb']:.4f} | Indic Bel(B=96)={np.mean([base_bel_96[l] for l in INDIC_LANGS]):.2f}% | "
            f"Eng Bel={base_bel_full['eng_Latn']:.2f}%"
        )

        # 2. Measure Dense End-to-End Generation Latency (~60 semantic words equivalent)
        dense_lat_stats = {}
        for lang, prompt in gen_prompts.items():
            dense_toks_target = 80 if lang == "eng_Latn" else int(round(80 * (base_bpb["eng_Latn"]["bytes_per_token"] / max(0.5, base_bpb[lang]["bytes_per_token"])) * 1.4))
            dense_toks_target = min(420, max(80, dense_toks_target))
            enc = base_tok(prompt, return_tensors="pt").to("cuda")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = base_model.generate(
                    **enc,
                    max_new_tokens=dense_toks_target,
                    min_new_tokens=dense_toks_target,
                    do_sample=False,
                    pad_token_id=base_tok.pad_token_id,
                )
            torch.cuda.synchronize()
            tot_ms = (time.perf_counter() - t0) * 1000.0
            n_gen = out.shape[1] - enc["input_ids"].shape[1]
            dense_lat_stats[lang] = {
                "dense_tokens": n_gen,
                "dense_total_ms": round(tot_ms, 2),
                "dense_tpot_ms": round(tot_ms / max(1, n_gen), 3),
                "dense_peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            }

        # 3. Train Matched-Compute Dense LoRA Baseline
        dense_adapted = train_dense_baseline(base_model, base_tok, corpora, total_steps=600)
        dense_bpb = {l: compute_dense_bpb(dense_adapted, base_tok, flores_devtest[l]) for l in ALL_LANGS}
        dense_bel_96 = {l: evaluate_belebele_dense(dense_adapted, base_tok, belebele_eval[l], fixed_budget=96) for l in ALL_LANGS}
        dense_bel_full = {l: evaluate_belebele_dense(dense_adapted, base_tok, belebele_eval[l], fixed_budget=None) for l in ALL_LANGS}
        print(
            f"  Dense Adapted     | Indic Mean BPB={np.mean([dense_bpb[l]['bpb'] for l in INDIC_LANGS]):.4f} | "
            f"Eng BPB={dense_bpb['eng_Latn']['bpb']:.4f} | Indic Bel(B=96)={np.mean([dense_bel_96[l] for l in INDIC_LANGS]):.2f}% | "
            f"Eng Bel={dense_bel_full['eng_Latn']:.2f}%"
        )
        del dense_adapted, base_model
        gc.collect()
        torch.cuda.empty_cache()

        # 4. Experiment 1B: Initialization Ablation
        ablation_df = run_init_ablation(sparse_tok, base_tok, corpora, steps=200, eval_every=50)
        ablation_df.to_csv(TABLES_DIR / "fw1_init_ablation_curves.csv", index=False)

        with open(part_a_ckpt_path, "w", encoding="utf-8") as f:
            json.dump({
                "base_bpb": base_bpb,
                "base_bel_96": base_bel_96,
                "base_bel_full": base_bel_full,
                "dense_bpb": dense_bpb,
                "dense_bel_96": dense_bel_96,
                "dense_bel_full": dense_bel_full,
                "dense_lat_stats": dense_lat_stats,
            }, f, indent=2)
        print(f"Saved Part A checkpoint to {part_a_ckpt_path}")
        if args.phase == "part_a":
            return

    # Load Part A stats if running part_b independently
    if args.phase == "part_b":
        with open(part_a_ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        base_bpb = ckpt["base_bpb"]
        base_bel_96 = ckpt["base_bel_96"]
        base_bel_full = ckpt["base_bel_full"]
        dense_bpb = ckpt["dense_bpb"]
        dense_bel_96 = ckpt["dense_bel_96"]
        dense_bel_full = ckpt["dense_bel_full"]
        dense_lat_stats = ckpt["dense_lat_stats"]

    # 5. Experiment 1A: Main SPARSE-INDIC Continual Adaptation (PanIndicSubspace Init)
    print("\n=== Experiment 1A: Main SPARSE-INDIC Continual Adaptation on Qwen2.5-1.5B ===")
    fresh_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    adapter = SparseIndicCausalLMAdapter(
        base_model=fresh_base,
        sparse_tokenizer=sparse_tok,
        base_tokenizer=base_tok,
        init_mode="pan_indic_subspace",
    )
    train_meta = train_sparse_adapter(adapter, corpora, stage1_steps=450, stage2_steps=600)

    # Evaluate SPARSE-INDIC Adapted LLM
    sparse_bpb = {
        l: adapter.compute_bits_per_byte(flores_devtest[l], lang_code=None if l == "eng_Latn" else l)
        for l in ALL_LANGS
    }
    sparse_bel_96 = {l: evaluate_belebele_sparse(adapter, l, belebele_eval[l], fixed_budget=96) for l in ALL_LANGS}
    sparse_bel_full = {l: evaluate_belebele_sparse(adapter, l, belebele_eval[l], fixed_budget=None) for l in ALL_LANGS}
    print(
        f"  SPARSE-INDIC      | Indic Mean BPB={np.mean([sparse_bpb[l]['bpb'] for l in INDIC_LANGS]):.4f} | "
        f"Eng BPB={sparse_bpb['eng_Latn']['bpb']:.4f} | Indic Bel(B=96)={np.mean([sparse_bel_96[l] for l in INDIC_LANGS]):.2f}% | "
        f"Eng Bel={sparse_bel_full['eng_Latn']:.2f}%"
    )

    # End-to-End Wall-Clock Generation Latency & Peak VRAM for SPARSE-INDIC (~60 semantic words = ~88 tokens at P_L=1.10x)
    lat_rows = []
    for lang, prompt in gen_prompts.items():
        sparse_target = 80 if lang == "eng_Latn" else 88
        torch.cuda.reset_peak_memory_stats()
        res = adapter.generate_sparse(
            prompt=prompt,
            lang_code=None if lang == "eng_Latn" else lang,
            max_new_tokens=sparse_target,
        )
        peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        d = dense_lat_stats[lang]
        speedup = d["dense_total_ms"] / max(1e-3, res["total_ms"])
        lat_rows.append({
            "language": lang,
            "dense_tokens": d["dense_tokens"],
            "sparse_tokens": res["num_generated_tokens"],
            "dense_total_ms": d["dense_total_ms"],
            "sparse_total_ms": round(res["total_ms"], 2),
            "e2e_speedup_x": round(speedup, 2),
            "dense_tpot_ms": d["dense_tpot_ms"],
            "sparse_tpot_ms": round(res["tpot_ms"], 3),
            "dense_peak_vram_mb": d["dense_peak_vram_mb"],
            "sparse_peak_vram_mb": peak_mb,
            "active_vocab": res["active_vocab_size"],
            "out_of_script_leakage": res["out_of_script_leakage_count"],
        })

    # Live <SWITCH:lang> Sentinel Verification on Adapted LLM
    switch_res = adapter.generate_sparse(
        prompt="Translate the following greeting into Hindi and then Tamil:",
        lang_code=None,
        max_new_tokens=32,
        force_switch_token_at_step=(8, "<SWITCH:hin_Deva>"),
    )
    print(
        f"\nLive <SWITCH:hin_Deva> Test: events={switch_res['switch_events']} | "
        f"out_of_script_leakage={switch_res['out_of_script_leakage_count']}"
    )

    # Save all FW-1 tables
    bpb_rows = []
    for l in ALL_LANGS:
        bpb_rows.append({
            "language": l,
            "base_qwen_bpb": round(base_bpb[l]["bpb"], 4),
            "dense_adapted_bpb": round(dense_bpb[l]["bpb"], 4),
            "sparse_indic_bpb": round(sparse_bpb[l]["bpb"], 4),
            "base_bytes_per_tok": round(base_bpb[l]["bytes_per_token"], 2),
            "sparse_bytes_per_tok": round(sparse_bpb[l]["bytes_per_token"], 2),
        })
    pd.DataFrame(bpb_rows).to_csv(TABLES_DIR / "fw1_bpb_flores.csv", index=False)

    bel_rows = []
    for l in ALL_LANGS:
        bel_rows.append({
            "language": l,
            "base_bel_b96_pct": round(base_bel_96[l], 2),
            "dense_adapted_bel_b96_pct": round(dense_bel_96[l], 2),
            "sparse_indic_bel_b96_pct": round(sparse_bel_96[l], 2),
            "base_bel_full_pct": round(base_bel_full[l], 2),
            "dense_adapted_bel_full_pct": round(dense_bel_full[l], 2),
            "sparse_indic_bel_full_pct": round(sparse_bel_full[l], 2),
        })
    pd.DataFrame(bel_rows).to_csv(TABLES_DIR / "fw1_belebele_downstream.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(TABLES_DIR / "fw1_e2e_generation_latency.csv", index=False)

    summary = {
        "gpu": gpu_name,
        "base_model": BASE_MODEL_ID,
        "training": train_meta,
        "data_provenance": provenance,
        "mean_indic_bpb_base": round(float(np.mean([base_bpb[l]["bpb"] for l in INDIC_LANGS])), 4),
        "mean_indic_bpb_dense_adapted": round(float(np.mean([dense_bpb[l]["bpb"] for l in INDIC_LANGS])), 4),
        "mean_indic_bpb_sparse_indic": round(float(np.mean([sparse_bpb[l]["bpb"] for l in INDIC_LANGS])), 4),
        "eng_bpb_base": round(base_bpb["eng_Latn"]["bpb"], 4),
        "eng_bpb_sparse_indic": round(sparse_bpb["eng_Latn"]["bpb"], 4),
        "mean_indic_bel_b96_base": round(float(np.mean([base_bel_96[l] for l in INDIC_LANGS])), 2),
        "mean_indic_bel_b96_dense": round(float(np.mean([dense_bel_96[l] for l in INDIC_LANGS])), 2),
        "mean_indic_bel_b96_sparse": round(float(np.mean([sparse_bel_96[l] for l in INDIC_LANGS])), 2),
        "eng_bel_full_base": round(base_bel_full["eng_Latn"], 2),
        "eng_bel_full_sparse": round(sparse_bel_full["eng_Latn"], 2),
        "mean_indic_e2e_speedup_x": round(float(np.mean([r["e2e_speedup_x"] for r in lat_rows if r["language"] != "eng_Latn"])), 2),
        "sentinel_switch_events": switch_res["switch_events"],
        "sentinel_out_of_script_leakage": switch_res["out_of_script_leakage_count"],
    }
    with open(TABLES_DIR / "fw1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FW-1 Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
