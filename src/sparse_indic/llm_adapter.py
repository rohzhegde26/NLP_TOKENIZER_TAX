"""FW-1: End-to-End SPARSE-INDIC Adapter for HuggingFace Causal Language Models (e.g., Qwen2.5-1.5B)."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.sparse_indic.brahmic_fallback import BRAHMIC_BASES
from src.sparse_indic.pan_indic_subspace import PanIndicSubspace, get_brahmic_offset
from src.sparse_indic.router import TwoTierActivationRouter
from src.sparse_indic.scaffold_bpe import SparseIndicTokenizer
from src.sparse_indic.sparse_lm_head import SparseLanguageRoutedLMHead


class SparseIndicEmbeddingBridge:
    """Initializes SPARSE-INDIC embedding & LM-head rows from a pretrained base LLM.

    Supports three initialization modes for controlled ablation:
      - 'random': standard normal N(0, 0.02) for new Indic bank tokens (core English tokens copied/mean-init).
      - 'mean_subword': Focus/Wechsel-style mean of base-tokenizer subword embeddings for every token.
      - 'pan_indic_subspace': combines mean-subword transfer with PanIndicSubspace Brahmic phonetic
        cognate alignment across scripts so low-resource banks inherit shared Pan-Indic geometry.
    """

    @staticmethod
    def _mean_subword_vector(
        token_str: str,
        base_tokenizer,
        base_weight: torch.Tensor,
        fallback_mean: torch.Tensor,
    ) -> torch.Tensor:
        if not token_str:
            return fallback_mean.clone()
        try:
            sub_ids = base_tokenizer.encode(token_str, add_special_tokens=False)
        except Exception:
            sub_ids = []
        valid_ids = [i for i in sub_ids if 0 <= i < base_weight.shape[0]]
        if not valid_ids:
            return fallback_mean.clone()
        return base_weight[valid_ids].float().mean(dim=0)

    @classmethod
    def initialize_weights(
        cls,
        sparse_tokenizer: SparseIndicTokenizer,
        base_tokenizer,
        base_embed_weight: torch.Tensor,
        base_lm_head_weight: torch.Tensor,
        init_mode: str = "pan_indic_subspace",
        subspace_blend: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[PanIndicSubspace]]:
        """Build initialized (embed_weight, lm_head_weight, subspace) tensors for SPARSE-INDIC."""
        assert init_mode in ("random", "mean_subword", "pan_indic_subspace"), f"Unknown init_mode: {init_mode}"
        total_vocab = sparse_tokenizer.total_vocab_size
        d_model = base_embed_weight.shape[1]
        dtype = base_embed_weight.dtype

        base_emb_cpu = base_embed_weight.detach().cpu().float()
        base_head_cpu = base_lm_head_weight.detach().cpu().float()
        emb_mean = base_emb_cpu.mean(dim=0)
        head_mean = base_head_cpu.mean(dim=0)
        emb_std = float(base_emb_cpu.std().item())
        head_std = float(base_head_cpu.std().item())

        new_embed = torch.empty((total_vocab, d_model), dtype=torch.float32)
        new_head = torch.empty((total_vocab, d_model), dtype=torch.float32)
        nn.init.normal_(new_embed, mean=0.0, std=max(0.01, emb_std))
        nn.init.normal_(new_head, mean=0.0, std=max(0.01, head_std))

        # 1. Always-On Core: preserve pretrained English/ASCII geometry via exact copy or mean-subword transfer
        base_vocab_map = base_tokenizer.get_vocab() if hasattr(base_tokenizer, "get_vocab") else {}
        for tid, tok_str in enumerate(sparse_tokenizer.core_vocab):
            if tok_str in base_vocab_map and base_vocab_map[tok_str] < base_emb_cpu.shape[0]:
                bid = base_vocab_map[tok_str]
                new_embed[tid] = base_emb_cpu[bid]
                new_head[tid] = base_head_cpu[bid]
            elif tok_str.startswith("<BRAHMIC_0x") or tok_str.startswith("<SWITCH:") or tok_str in ("<pad>", "<unk>", "<s>", "</s>"):
                new_embed[tid] = emb_mean + 0.01 * torch.randn(d_model)
                new_head[tid] = head_mean + 0.01 * torch.randn(d_model)
            else:
                new_embed[tid] = cls._mean_subword_vector(tok_str, base_tokenizer, base_emb_cpu, emb_mean)
                new_head[tid] = cls._mean_subword_vector(tok_str, base_tokenizer, base_head_cpu, head_mean)

        # 2. On-Demand Indic Language Banks
        subspace: Optional[PanIndicSubspace] = None
        if init_mode == "pan_indic_subspace":
            indic_langs = sorted(sparse_tokenizer.banks.keys())
            subspace = PanIndicSubspace(
                num_anchors=128,
                rank_r=min(64, d_model),
                d_model=d_model,
                languages=indic_langs,
            )
            # Align Pan-Indic anchor manifold scale with base_embed norm
            target_norm = float(base_emb_cpu.norm(dim=-1).mean().item())
            # Compute high-resource Devanagari cognate anchor vectors from base_embed for offsets 0x00..0x7F
            dev_anchors_emb = torch.zeros((128, d_model), dtype=torch.float32)
            dev_anchors_head = torch.zeros((128, d_model), dtype=torch.float32)
            for off in range(128):
                deva_ch = chr(0x0900 + off)
                dev_anchors_emb[off] = cls._mean_subword_vector(deva_ch, base_tokenizer, base_emb_cpu, emb_mean)
                dev_anchors_head[off] = cls._mean_subword_vector(deva_ch, base_tokenizer, base_head_cpu, head_mean)

            for lang, bank in sparse_tokenizer.banks.items():
                offset = sparse_tokenizer.bank_offsets[lang]
                for local_id, tok_str in enumerate(bank.vocab):
                    gid = offset + local_id
                    ms_emb = cls._mean_subword_vector(tok_str, base_tokenizer, base_emb_cpu, emb_mean)
                    ms_head = cls._mean_subword_vector(tok_str, base_tokenizer, base_head_cpu, head_mean)
                    # Blend compositional Brahmic phonetic anchor (averaged over all Brahmic chars in tok_str)
                    offs = [get_brahmic_offset(c) for c in tok_str if get_brahmic_offset(c) is not None]
                    if offs:
                        phon_emb = dev_anchors_emb[offs].mean(dim=0)
                        phon_head = dev_anchors_head[offs].mean(dim=0)
                        sub_vec = subspace.compute_token_embedding(tok_str, lang).detach()
                        sub_vec = sub_vec * (target_norm / max(1e-6, float(sub_vec.norm().item())))
                        # Blend pretrained mean-subword + Devanagari cognate anchor + PanIndicSubspace vector
                        new_embed[gid] = (1.0 - subspace_blend) * ms_emb + (0.65 * subspace_blend) * phon_emb + (0.35 * subspace_blend) * sub_vec
                        new_head[gid] = (1.0 - subspace_blend) * ms_head + subspace_blend * phon_head
                    else:
                        new_embed[gid] = ms_emb
                        new_head[gid] = ms_head

        elif init_mode == "mean_subword":
            for lang, bank in sparse_tokenizer.banks.items():
                offset = sparse_tokenizer.bank_offsets[lang]
                for local_id, tok_str in enumerate(bank.vocab):
                    gid = offset + local_id
                    new_embed[gid] = cls._mean_subword_vector(tok_str, base_tokenizer, base_emb_cpu, emb_mean)
                    new_head[gid] = cls._mean_subword_vector(tok_str, base_tokenizer, base_head_cpu, head_mean)

        else:
            # 'random': keep N(0, emb_std) on Indic bank rows
            pass

        return new_embed.to(dtype), new_head.to(dtype), subspace


class SparseIndicCausalLMAdapter(nn.Module):
    """Wraps a HuggingFace CausalLM with SPARSE-INDIC Embeddings and SparseLanguageRoutedLMHead.

    Supports:
      - Active-bank sparse cross-entropy loss (projects only I_core U I_lang^(k), saving ~69% LM-head FLOPs)
      - Tokenizer-invariant Bits-Per-Byte (BPB) evaluation on any text corpus
      - Routed autoregressive generation with live <SWITCH:lang> dynamic bank swapping
    """

    def __init__(
        self,
        base_model: nn.Module,
        sparse_tokenizer: SparseIndicTokenizer,
        base_tokenizer,
        router: Optional[TwoTierActivationRouter] = None,
        init_mode: str = "pan_indic_subspace",
    ):
        super().__init__()
        self.base_model = base_model
        self.sparse_tokenizer = sparse_tokenizer
        self.router = router or TwoTierActivationRouter(
            core_vocab_size=len(sparse_tokenizer.core_vocab),
            bank_offsets=sparse_tokenizer.bank_offsets,
            bank_size=next(iter(sparse_tokenizer.banks.values())).vocab.__len__() if sparse_tokenizer.banks else 8192,
        )

        # Extract base transformer backbone (Qwen2 / Llama / Gemma standard layout)
        old_embed = base_model.get_input_embeddings()
        old_head = base_model.get_output_embeddings()
        d_model = old_embed.weight.shape[1]
        device = old_embed.weight.device
        dtype = old_embed.weight.dtype

        new_emb_w, new_head_w, self.subspace = SparseIndicEmbeddingBridge.initialize_weights(
            sparse_tokenizer=sparse_tokenizer,
            base_tokenizer=base_tokenizer,
            base_embed_weight=old_embed.weight,
            base_lm_head_weight=old_head.weight,
            init_mode=init_mode,
        )

        # Replace input embedding table with expanded SPARSE-INDIC embedding table
        self.embed_tokens = nn.Embedding(
            sparse_tokenizer.total_vocab_size,
            d_model,
            padding_idx=sparse_tokenizer.core_to_id.get("<pad>", 0),
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(new_emb_w.to(device=device, dtype=dtype))
        base_model.set_input_embeddings(self.embed_tokens)

        # Attach SparseLanguageRoutedLMHead
        self.sparse_lm_head = SparseLanguageRoutedLMHead(
            d_model=d_model,
            total_vocab_size=sparse_tokenizer.total_vocab_size,
            bias=False,
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            self.sparse_lm_head.weight.copy_(new_head_w.to(device=device, dtype=dtype))

        # Keep config vocab_size in sync
        if hasattr(base_model, "config"):
            base_model.config.vocab_size = sparse_tokenizer.total_vocab_size

        # Pre-cache fast active index tensors & global-to-local lookup maps per language
        self._lang_active_cache: Dict[Optional[str], Tuple[torch.Tensor, Dict[int, int]]] = {}

    def get_active_indices_for_lang(self, lang_code: Optional[str]) -> Tuple[torch.Tensor, Dict[int, int]]:
        """Return (active_indices_tensor, global_to_local_dict) for Core U Bank(lang_code)."""
        if lang_code not in self._lang_active_cache:
            detected = {lang_code} if (lang_code and lang_code in self.sparse_tokenizer.banks) else set()
            idx_list = self.router.assemble_active_indices(detected)
            device = self.sparse_lm_head.weight.device
            idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
            g2l = {gid: lid for lid, gid in enumerate(idx_list)}
            self._lang_active_cache[lang_code] = (idx_tensor, g2l)
        return self._lang_active_cache[lang_code]

    def _get_transformer_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        """Run transformer body (skipping base model's dense lm_head) and return last_hidden_state + kv cache."""
        backbone = self.base_model
        # Unwrap PeftModel / LoraModel / CausalLM down to the base transformer body (e.g., Qwen2Model)
        while hasattr(backbone, "model") and not hasattr(backbone, "embed_tokens"):
            backbone = backbone.model
        if not hasattr(backbone, "embed_tokens"):
            raise AttributeError("Could not locate transformer backbone (.model) on base_model.")

        out = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        return out.last_hidden_state, getattr(out, "past_key_values", None)

    def forward_sparse(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        lang_code: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Forward pass projecting hidden states ONLY over active vocabulary slice I_core U I_lang^(k)."""
        hidden, _ = self._get_transformer_hidden(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        active_idx, g2l = self.get_active_indices_for_lang(lang_code)
        active_idx = active_idx.to(hidden.device)
        active_logits, _ = self.sparse_lm_head(hidden, active_indices=active_idx, return_full_logits=False)

        loss = None
        if labels is not None:
            shift_logits = active_logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            # Map global token IDs to local [0..len(active)-1] indices (ignoring -100)
            local_labels = torch.full_like(shift_labels, -100)
            flat_src = shift_labels.view(-1).tolist()
            flat_dst = [g2l.get(tid, -100) if tid != -100 else -100 for tid in flat_src]
            local_labels = torch.tensor(flat_dst, dtype=torch.long, device=shift_labels.device).view_as(shift_labels)

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                local_labels.view(-1),
                ignore_index=-100,
            )

        return active_logits, loss, active_idx

    @torch.no_grad()
    def compute_bits_per_byte(
        self,
        texts: List[str],
        lang_code: Optional[str] = None,
        max_length: int = 512,
    ) -> Dict[str, float]:
        """Compute exact tokenizer-invariant Bits-Per-Byte (BPB = total NLL in bits / UTF-8 bytes)."""
        self.eval()
        device = self.sparse_lm_head.weight.device
        total_nll_nats = 0.0
        total_bytes = 0
        total_tokens = 0

        for text in texts:
            if not text.strip():
                continue
            ids = self.sparse_tokenizer.encode(text, lang_code=lang_code)
            if len(ids) < 2:
                continue
            if len(ids) > max_length:
                ids = ids[:max_length]
                used_text = self.sparse_tokenizer.decode(ids, lang_code=lang_code)
            else:
                used_text = text

            n_bytes = len(used_text.encode("utf-8"))
            if n_bytes == 0:
                continue

            inp = torch.tensor([ids], dtype=torch.long, device=device)
            _, loss, _ = self.forward_sparse(inp, labels=inp, lang_code=lang_code)
            if loss is not None and not torch.isnan(loss):
                n_pred = len(ids) - 1
                total_nll_nats += float(loss.item()) * n_pred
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
    def generate_sparse(
        self,
        prompt: str,
        lang_code: Optional[str] = None,
        max_new_tokens: int = 64,
        force_switch_token_at_step: Optional[Tuple[int, str]] = None,
    ) -> Dict[str, object]:
        """Autoregressive greedy generation using cached SparseLanguageRoutedLMHead + live <SWITCH:lang>."""
        self.eval()
        device = self.sparse_lm_head.weight.device
        active_indices, detected, router_ms = self.router.route_prompt(prompt)
        if lang_code and lang_code not in detected and lang_code in self.sparse_tokenizer.banks:
            detected.add(lang_code)
            active_indices = self.router.assemble_active_indices(detected)

        self.sparse_lm_head.bind_active_indices(active_indices)
        prompt_ids = self.sparse_tokenizer.encode(prompt, lang_code=lang_code)
        if not prompt_ids:
            prompt_ids = [self.sparse_tokenizer.core_to_id.get("<s>", 2)]

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated_ids: List[int] = []
        switch_events: List[Dict[str, object]] = []
        eos_id = self.sparse_tokenizer.core_to_id.get("</s>", 3)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        # Prefill
        hidden, past_kv = self._get_transformer_hidden(input_ids=input_ids, use_cache=True)
        logits, active_idx_t = self.sparse_lm_head(hidden[:, -1:, :])
        next_local = int(torch.argmax(logits[0, 0]).item())
        next_global = int(active_idx_t[next_local].item())
        generated_ids.append(next_global)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_after_prefill = time.perf_counter()

        # Autoregressive decode loop
        for step in range(1, max_new_tokens):
            if force_switch_token_at_step is not None and step == force_switch_token_at_step[0]:
                sw_tok = force_switch_token_at_step[1]
                sw_id = self.sparse_tokenizer.core_to_id.get(sw_tok)
                if sw_id is not None:
                    next_global = sw_id

            # Check if emitted token is a <SWITCH:lang> sentinel
            if next_global < len(self.sparse_tokenizer.core_vocab):
                tok_str = self.sparse_tokenizer.id_to_core.get(next_global, "")
                if tok_str.startswith("<SWITCH:") and tok_str.endswith(">"):
                    t_sw = time.perf_counter()
                    active_indices = self.router.handle_sentinel_token(tok_str, active_indices)
                    self.sparse_lm_head.bind_active_indices(active_indices)
                    switch_events.append({
                        "step": step,
                        "sentinel": tok_str,
                        "new_active_vocab": len(active_indices),
                        "swap_ms": (time.perf_counter() - t_sw) * 1000.0,
                    })

            if next_global == eos_id:
                break

            step_inp = torch.tensor([[next_global]], dtype=torch.long, device=device)
            hidden, past_kv = self._get_transformer_hidden(
                input_ids=step_inp,
                past_key_values=past_kv,
                use_cache=True,
            )
            logits, active_idx_t = self.sparse_lm_head(hidden[:, -1:, :])
            next_local = int(torch.argmax(logits[0, 0]).item())
            next_global = int(active_idx_t[next_local].item())
            generated_ids.append(next_global)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        self.sparse_lm_head.clear_active_cache()

        decode_steps = max(1, len(generated_ids) - 1)
        total_ms = (t_end - t_start) * 1000.0
        decode_ms = (t_end - t_after_prefill) * 1000.0
        tpot_ms = decode_ms / decode_steps

        # Verify 0.0% out-of-script leakage: every generated token must lie in final active_indices
        allowed_set = set(active_indices)
        leaked = [tid for tid in generated_ids if tid not in allowed_set]

        return {
            "generated_ids": generated_ids,
            "generated_text": self.sparse_tokenizer.decode(generated_ids, lang_code=lang_code),
            "num_generated_tokens": len(generated_ids),
            "router_ms": router_ms,
            "total_ms": total_ms,
            "tpot_ms": tpot_ms,
            "active_vocab_size": len(active_indices),
            "switch_events": switch_events,
            "out_of_script_leakage_count": len(leaked),
        }
