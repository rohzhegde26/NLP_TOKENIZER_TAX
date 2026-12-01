"""Generalized Script-Relative 1-Token Fallback (FW-4) for Brahmic, Perso-Arabic, Ol Chiki, Thai, and Ethiopic."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.sparse_indic.brahmic_fallback import BRAHMIC_BASES, BRAHMIC_OFFSET_TOKENS

# 384 Script-Relative Offset Tokens:
#   0x000..0x07F -> <BRAHMIC_0x00> .. <BRAHMIC_0x7F>  (100% compatible with Phase 2)
#   0x080..0x0FF -> <SCRIPT_0x80>  .. <SCRIPT_0xFF>   (Perso-Arabic upper half, Ethiopic page 1)
#   0x100..0x17F -> <SCRIPT_0x100> .. <SCRIPT_0x17F>  (Ethiopic page 2, Arabic Supplement 0x0750..0x077F)
SCRIPT_EXT_TOKENS_80_FF = [f"<SCRIPT_0x{i:02X}>" for i in range(0x80, 0x100)]
SCRIPT_EXT_TOKENS_100_17F = [f"<SCRIPT_0x{i:03X}>" for i in range(0x100, 0x180)]
ALL_SCRIPT_OFFSET_TOKENS: List[str] = (
    list(BRAHMIC_OFFSET_TOKENS) + SCRIPT_EXT_TOKENS_80_FF + SCRIPT_EXT_TOKENS_100_17F
)


@dataclass(frozen=True)
class ScriptBlockSpec:
    """Specification of a Unicode script block mapped to 1-token relative offsets."""
    script_code: str
    base: int
    size: int
    extra_ranges: Tuple[Tuple[int, int, int], ...] = ()  # (start_cp, end_cp, offset_base)


SCRIPT_SPECS: Dict[str, ScriptBlockSpec] = {
    # 9 Indic Brahmic scripts (128 code points each)
    "Deva": ScriptBlockSpec("Deva", 0x0900, 128),
    "Beng": ScriptBlockSpec("Beng", 0x0980, 128),
    "Guru": ScriptBlockSpec("Guru", 0x0A00, 128),
    "Gujr": ScriptBlockSpec("Gujr", 0x0A80, 128),
    "Orya": ScriptBlockSpec("Orya", 0x0B00, 128),
    "Taml": ScriptBlockSpec("Taml", 0x0B80, 128),
    "Telu": ScriptBlockSpec("Telu", 0x0C00, 128),
    "Knda": ScriptBlockSpec("Knda", 0x0C80, 128),
    "Mlym": ScriptBlockSpec("Mlym", 0x0D00, 128),
    # Perso-Arabic: 0x0600-0x06FF (256 slots -> 0x00..0xFF) + Arabic Supplement 0x0750-0x077F (48 slots -> 0x100..0x12F)
    "Arab": ScriptBlockSpec("Arab", 0x0600, 256, extra_ranges=((0x0750, 0x077F, 0x100),)),
    # Ol Chiki (Santali): 0x1C50-0x1C7F (48 slots -> 0x00..0x2F)
    "Olck": ScriptBlockSpec("Olck", 0x1C50, 48),
    # Thai (Southeast Asian Brahmic): 0x0E00-0x0E7F (128 slots -> 0x00..0x7F)
    "Thai": ScriptBlockSpec("Thai", 0x0E00, 128),
    # Ethiopic (Amharic): 0x1200-0x137F (384 slots -> 0x00..0x17F)
    "Ethi": ScriptBlockSpec("Ethi", 0x1200, 384),
}

LANG_TO_SCRIPT: Dict[str, str] = {
    "hin_Deva": "Deva",
    "mar_Deva": "Deva",
    "npi_Deva": "Deva",
    "mai_Deva": "Deva",
    "san_Deva": "Deva",
    "ben_Beng": "Beng",
    "asm_Beng": "Beng",
    "mni_Beng": "Beng",
    "pan_Guru": "Guru",
    "guj_Gujr": "Gujr",
    "ory_Orya": "Orya",
    "tam_Taml": "Taml",
    "tel_Telu": "Telu",
    "kan_Knda": "Knda",
    "mal_Mlym": "Mlym",
    "urd_Arab": "Arab",
    "snd_Arab": "Arab",
    "kas_Arab": "Arab",
    "sat_Olck": "Olck",
    "tha_Thai": "Thai",
    "amh_Ethi": "Ethi",
}


def offset_to_token(offset: int) -> Optional[str]:
    """Format an integer offset (0..383) as its canonical 1-token literal."""
    if 0 <= offset < 0x80:
        return f"<BRAHMIC_0x{offset:02X}>"
    if 0x80 <= offset < 0x100:
        return f"<SCRIPT_0x{offset:02X}>"
    if 0x100 <= offset < 0x180:
        return f"<SCRIPT_0x{offset:03X}>"
    return None


def token_to_offset(token_str: str) -> Optional[int]:
    """Parse a <BRAHMIC_0x..> or <SCRIPT_0x..> literal back into its integer offset."""
    if token_str.startswith("<BRAHMIC_0x") and token_str.endswith(">") and len(token_str) == 14:
        try:
            return int(token_str[11:13], 16)
        except ValueError:
            return None
    if token_str.startswith("<SCRIPT_0x") and token_str.endswith(">") and len(token_str) in (13, 14):
        try:
            return int(token_str[10:-1], 16)
        except ValueError:
            return None
    return None


class ScriptBlockRegistry:
    """Registry mapping languages and code points to generalized 1-token script-relative offsets."""

    def __init__(self) -> None:
        self.specs = SCRIPT_SPECS
        self.lang_to_script = LANG_TO_SCRIPT

    def get_spec_for_lang(self, lang_code: Optional[str]) -> Optional[ScriptBlockSpec]:
        if not lang_code:
            return None
        sc = self.lang_to_script.get(lang_code)
        return self.specs.get(sc) if sc else None

    def detect_spec_for_char(self, c: str) -> Optional[ScriptBlockSpec]:
        cp = ord(c)
        for spec in self.specs.values():
            if spec.base <= cp < spec.base + spec.size:
                return spec
            for start_cp, end_cp, _ in spec.extra_ranges:
                if start_cp <= cp <= end_cp:
                    return spec
        return None

    def is_supported_script_char(self, c: str) -> bool:
        return self.detect_spec_for_char(c) is not None

    def encode_oov_char(self, c: str, lang_code: Optional[str] = None) -> Optional[str]:
        cp = ord(c)
        spec = self.get_spec_for_lang(lang_code)
        if spec is not None:
            if spec.base <= cp < spec.base + spec.size:
                return offset_to_token(cp - spec.base)
            for start_cp, end_cp, off_base in spec.extra_ranges:
                if start_cp <= cp <= end_cp:
                    return offset_to_token(off_base + (cp - start_cp))

        # Auto-detect script block if lang_code omitted or char belongs to another registered script
        detected = self.detect_spec_for_char(c)
        if detected is not None:
            if detected.base <= cp < detected.base + detected.size:
                return offset_to_token(cp - detected.base)
            for start_cp, end_cp, off_base in detected.extra_ranges:
                if start_cp <= cp <= end_cp:
                    return offset_to_token(off_base + (cp - start_cp))
        return None

    def decode_offset_token(self, token_str: str, lang_code: Optional[str] = None) -> Optional[str]:
        offset = token_to_offset(token_str)
        if offset is None:
            return None
        spec = self.get_spec_for_lang(lang_code) or self.specs["Deva"]
        if 0 <= offset < spec.size:
            return chr(spec.base + offset)
        for start_cp, end_cp, off_base in spec.extra_ranges:
            span = end_cp - start_cp + 1
            if off_base <= offset < off_base + span:
                return chr(start_cp + (offset - off_base))
        return None


DEFAULT_REGISTRY = ScriptBlockRegistry()


def encode_script_oov_char(c: str, lang_code: Optional[str] = None) -> Optional[str]:
    return DEFAULT_REGISTRY.encode_oov_char(c, lang_code=lang_code)


def decode_script_offset_token(token_str: str, lang_code: Optional[str] = None) -> Optional[str]:
    return DEFAULT_REGISTRY.decode_offset_token(token_str, lang_code=lang_code)


class GeneralizedScriptFallbackHandler:
    """Manages 1-token OOV fallback & lossless detokenization across all 13 registered Unicode scripts."""

    def __init__(self, token_to_id: Dict[str, int], id_to_token: Dict[int, str]):
        self.token_to_id = token_to_id
        self.id_to_token = id_to_token
        self.registry = DEFAULT_REGISTRY

    def is_script_offset_token(self, token_id: int) -> bool:
        tok_str = self.id_to_token.get(token_id, "")
        return token_to_offset(tok_str) is not None

    def encode_char(self, c: str, lang_code: Optional[str]) -> Optional[int]:
        tok_str = self.registry.encode_oov_char(c, lang_code)
        if tok_str and tok_str in self.token_to_id:
            return self.token_to_id[tok_str]
        return None

    def decode_id(self, token_id: int, lang_code: Optional[str]) -> Optional[str]:
        tok_str = self.id_to_token.get(token_id, "")
        return self.registry.decode_offset_token(tok_str, lang_code)
