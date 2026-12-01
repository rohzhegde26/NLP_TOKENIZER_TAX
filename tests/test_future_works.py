"""Automated Verification Suite for Future Works 1, 2, 4, and 7."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.loader import get_belebele_data, get_code_mix_probes, get_flores_sentences
from src.sparse_indic.extended_pretokenizer import (
    ExtendedMultiScriptPreTokenizer,
    is_extended_bare_dependent_char,
)
from src.sparse_indic.extended_tokenizer import ExtendedSparseIndicTokenizer
from src.sparse_indic.learned_router import LearnedMultilingualRouter, SHARED_SCRIPT_CLUSTERS
from src.sparse_indic.llm_adapter import SparseIndicCausalLMAdapter
from src.sparse_indic.scaffold_bpe import LanguageBank, SparseIndicTokenizer
from src.sparse_indic.script_fallback import DEFAULT_REGISTRY
from src.sparse_indic.sparse_lm_head import SparseLanguageRoutedLMHead

EXT_CORE_PATH = REPO_ROOT / "data" / "core_vocab_extended.json"
EXT_BANKS_DIR = REPO_ROOT / "data" / "sparse_indic_extended_banks"
ROUTER_MODEL_PATH = REPO_ROOT / "data" / "learned_router_model.json"


# ---------------------------------------------------------------------------
# FW-4: Extended 21-Language Multi-Script SPARSE-INDIC Tests
# ---------------------------------------------------------------------------
class TestFW4_ExtendedMultiScript:
    def test_generalized_1_token_oov_fallback_all_scripts(self):
        """Every registered script (Brahmic, Perso-Arabic, Ol Chiki, Thai, Ethiopic) maps to 1-token offset losslessly."""
        test_cases = [
            ("hin_Deva", chr(0x0970)),   # Devanagari abbreviation sign
            ("urd_Arab", chr(0x06C1)),   # Urdu Heh Goal
            ("snd_Arab", chr(0x0755)),   # Arabic Supplement
            ("sat_Olck", chr(0x1C65)),   # Ol Chiki letter
            ("tha_Thai", chr(0x0E5B)),   # Thai khomut
            ("amh_Ethi", chr(0x135A)),   # Ethiopic upper page
        ]
        for lang, ch in test_cases:
            tok = DEFAULT_REGISTRY.encode_oov_char(ch, lang_code=lang)
            assert tok is not None, f"Failed to encode OOV {lang} U+{ord(ch):04X}"
            dec = DEFAULT_REGISTRY.decode_offset_token(tok, lang_code=lang)
            assert dec == ch, f"Lossless decode failed for {lang}: got {dec!r} != {ch!r}"

    def test_perso_arabic_and_thai_combining_guard(self):
        """Perso-Arabic harakat and Thai combining marks cannot start a valid subword."""
        pretok = ExtendedMultiScriptPreTokenizer()
        assert not pretok.is_valid_subword("\u064Eabc")  # Arabic Fatha
        assert not pretok.is_valid_subword("\u0E34ก")    # Thai Sara I
        assert pretok.is_valid_subword("کتاب")
        assert pretok.is_valid_subword("ภาษาไทย")

    def test_extended_21lang_sparsity_and_lossless_roundtrip(self):
        """Extended 21-bank tokenizer achieves >= 80% FLOP reduction and 100% lossless round-trip."""
        if not EXT_CORE_PATH.exists():
            pytest.skip("Extended tokenizer not built yet")
        tok = ExtendedSparseIndicTokenizer.load_from_dir(EXT_CORE_PATH, EXT_BANKS_DIR)
        assert len(tok.banks) == 21
        active_vocab = len(tok.core_vocab) + 8192
        flop_red = (1.0 - active_vocab / tok.total_vocab_size) * 100.0
        assert flop_red >= 80.0, f"Expected >= 80% FLOP reduction at 21 banks, got {flop_red:.2f}%"

        # Verify 100% lossless round-trip across non-Brahmic + new scheduled languages
        for lang in ("urd_Arab", "snd_Arab", "kas_Arab", "sat_Olck", "mai_Deva", "san_Deva", "mni_Beng", "tha_Thai", "amh_Ethi"):
            sents = get_flores_sentences(lang, "devtest")[:100]
            for s in sents:
                ids = tok.encode(s, lang_code=lang)
                assert tok.decode(ids, lang_code=lang) == s, f"Lossless mismatch in {lang}"


# ---------------------------------------------------------------------------
# FW-2: Learned Shared-Script & Code-Mix Router Tests
# ---------------------------------------------------------------------------
class TestFW2_LearnedMultilingualRouter:
    def test_shared_script_disambiguation_and_english_rejection(self):
        if not ROUTER_MODEL_PATH.exists() or not EXT_CORE_PATH.exists():
            pytest.skip("Learned router model not trained yet")
        tok = ExtendedSparseIndicTokenizer.load_from_dir(EXT_CORE_PATH, EXT_BANKS_DIR)
        router = LearnedMultilingualRouter.load_model(
            ROUTER_MODEL_PATH,
            core_vocab_size=len(tok.core_vocab),
            bank_offsets=tok.bank_offsets,
            bank_size=8192,
        )

        # Shared-script accuracy on FLORES devtest sample across Devanagari, Bengali, Perso-Arabic
        correct, total = 0, 0
        latencies = []
        for cluster_langs in SHARED_SCRIPT_CLUSTERS.values():
            for lang in cluster_langs:
                for s in get_flores_sentences(lang, "devtest")[:50]:
                    _, det, lat_ms = router.route_prompt(s)
                    latencies.append(lat_ms)
                    total += 1
                    if lang in det:
                        correct += 1
        acc = (correct / total) * 100.0
        p50_ms = float(np.percentile(latencies, 50))
        assert acc >= 90.0, f"Shared-script disambiguation accuracy too low: {acc:.2f}%"
        assert p50_ms < 1.0, f"Median routing latency exceeded 1.0 ms: {p50_ms:.3f} ms"

        # Pure English false-positive rate < 0.5%
        eng_bel = get_belebele_data("eng_Latn")[:200]
        fp = sum(1 for r in eng_bel if len(router.detect_languages(r["flores_passage"] + " " + r["question"])) > 0)
        fp_rate = (fp / len(eng_bel)) * 100.0
        assert fp_rate <= 0.5, f"Pure English false-positive rate too high: {fp_rate:.2f}%"

        # Dynamic <SWITCH:lang> sentinel swap on SparseLanguageRoutedLMHead
        lm_head = SparseLanguageRoutedLMHead(d_model=64, total_vocab_size=tok.total_vocab_size)
        active_idx, _, _ = router.route_prompt("Hello world")
        lm_head.bind_active_indices(active_idx)
        new_idx, swap_ms = router.apply_sentinel_switch("<SWITCH:urd_Arab>", lm_head, active_idx)
        assert len(new_idx) == len(tok.core_vocab) + 8192
        assert swap_ms < 200.0


# ---------------------------------------------------------------------------
# FW-1: End-to-End SparseIndicCausalLMAdapter CPU Integration Smoke Test
# ---------------------------------------------------------------------------
class _DummyBaseTokenizer:
    def get_vocab(self):
        return {"a": 1, "b": 2, "hello": 3, " ": 4}

    def encode(self, text: str, add_special_tokens: bool = False):
        return [1 + (ord(c) % 60) for c in text] or [1]


class TestFW1_SparseIndicLLMAdapter:
    def test_sparse_forward_backward_and_sentinel_generation_cpu(self):
        """Verify SparseIndicCausalLMAdapter forward/backward sparse CE, pan_indic_subspace init, and generation on CPU."""
        core_vocab = ["<pad>", "<unk>", "<s>", "</s>", " ", "hello", "world", "<SWITCH:hin_Deva>", "1", "2", "3", "4"] + [
            chr(cp) for cp in range(97, 123)
        ]
        hin_bank = LanguageBank(lang_code="hin_Deva", vocab=["नमस्ते", "भारत", "क", "ख", "ग", "न", "म", "स"], merges=[])
        tam_bank = LanguageBank(lang_code="tam_Taml", vocab=["வணக்கம்", "தமிழ்", "க", "ச", "ட", "த", "ப", "ம"], merges=[])
        sparse_tok = SparseIndicTokenizer(core_vocab=core_vocab, banks={"hin_Deva": hin_bank, "tam_Taml": tam_bank})

        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        tiny_model = Qwen2ForCausalLM(cfg)
        adapter = SparseIndicCausalLMAdapter(
            base_model=tiny_model,
            sparse_tokenizer=sparse_tok,
            base_tokenizer=_DummyBaseTokenizer(),
            init_mode="pan_indic_subspace",
        )

        # Forward + Backward with active-bank sparse cross-entropy
        ids = sparse_tok.encode("hello नमस्ते भारत", lang_code="hin_Deva")
        inp = torch.tensor([ids], dtype=torch.long)
        logits, loss, active_idx = adapter.forward_sparse(inp, labels=inp, lang_code="hin_Deva")
        assert logits.shape[-1] == len(core_vocab) + len(hin_bank.vocab)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert adapter.sparse_lm_head.weight.grad is not None

        # Bits-Per-Byte computation
        bpb_res = adapter.compute_bits_per_byte(["hello नमस्ते भारत"], lang_code="hin_Deva")
        assert bpb_res["bpb"] > 0.0

        # Routed autoregressive generation with live <SWITCH:hin_Deva> sentinel & 0 leakage
        gen_res = adapter.generate_sparse(
            prompt="hello world",
            lang_code=None,
            max_new_tokens=6,
            force_switch_token_at_step=(2, "<SWITCH:hin_Deva>"),
        )
        assert gen_res["out_of_script_leakage_count"] == 0
        assert len(gen_res["switch_events"]) == 1
        assert gen_res["switch_events"][0]["sentinel"] == "<SWITCH:hin_Deva>"
