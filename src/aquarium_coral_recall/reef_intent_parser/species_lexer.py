"""Bilingual coral species lexer, hobbyist alias expansion, and tank sanity checks."""

from __future__ import annotations

import re
import unicodedata

from aquarium_coral_recall.reef_intent_parser.contracts import (
    CoralGroupHint,
    TankTelemetry,
    TokenSpan,
)

LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_.]*")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

GENUS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "acropora": ("acropora", "长枝", "鹿角", "轴孔", "草莓蛋糕", "红地球", "华特迪士尼", "wd", "tenuis", "millepora"),
    "montipora": ("montipora", "瓦片", "灵芝", "表孔", "monti", "cap"),
    "stylophora": ("stylophora", "猫爪", "猫骨", "米尔卡", "milka", "stylo"),
    "seriatopora": ("seriatopora", "鸟巢", "细针", "birdsnest"),
    "euphyllia": ("euphyllia", "火柴头", "金火柴", "圣杯", "榔头", "金榔头", "提子", "torch", "hammer"),
    "goniopora": ("goniopora", "单胞", "红单胞", "红单", "圆帽", "goni"),
    "trachyphyllia": ("trachyphyllia", "八字脑", "彩虹脑", "底沙脑", "trachy"),
    "micromussa": ("micromussa", "糖果脑", "澳糖", "acan"),
    "catalaphyllia": ("catalaphyllia", "优雅", "万花筒", "elegance"),
    "zoanthus": ("zoanthus", "纽扣", "金纽扣", "zoa"),
    "discosoma": ("discosoma", "气泡菇", "西瓜菇", "mushroom", "菇"),
    "sarcophyton": ("sarcophyton", "皮革", "花环", "toadstool", "leather"),
    "ricordea": ("ricordea", "虎耳", "加勒比虎耳"),
}

SLANG_TO_TERMS: dict[str, tuple[str, ...]] = {
    "长枝": ("acropora", "tenuis", "branching", "sps"),
    "草莓蛋糕": ("acropora", "millepora", "shortcake", "sps"),
    "红地球": ("acropora", "hyacinthus", "table", "sps"),
    "瓦片": ("montipora", "capricornis", "plating", "sps"),
    "猫爪": ("stylophora", "pistillata", "sps"),
    "鸟巢": ("seriatopora", "hystrix", "sps"),
    "火柴头": ("euphyllia", "glabrescens", "torch", "lps"),
    "金火柴": ("euphyllia", "glabrescens", "gold", "torch", "lps"),
    "金榔头": ("euphyllia", "paraancora", "hammer", "lps"),
    "榔头": ("euphyllia", "paraancora", "hammer", "lps"),
    "红单胞": ("goniopora", "stokesi", "crimson", "lps"),
    "单胞": ("goniopora", "stokesi", "lps"),
    "八字脑": ("trachyphyllia", "geoffroyi", "sandbed", "lps"),
    "糖果脑": ("micromussa", "lordhowensis", "acan", "lps"),
    "优雅": ("catalaphyllia", "jardinei", "elegance", "lps"),
    "纽扣": ("zoanthus", "sociatus", "zoa", "soft"),
    "气泡菇": ("discosoma", "striata", "mushroom", "soft"),
    "皮革": ("sarcophyton", "ehrenbergi", "toadstool", "soft"),
    "虎耳": ("ricordea", "florida", "soft"),
    "高光": ("high-par", "sps"),
    "强水流": ("high-flow", "sps"),
    "新手": ("hardy", "moderate-par"),
}


def normalize_nfkc_lower(text: str) -> str:
    """Normalize text with NFKC while preserving length mapping per token."""
    return unicodedata.normalize("NFKC", text).lower().strip()


def lex_coral_query(raw_query: str) -> list[TokenSpan]:
    """Extract Latin binomials, CJK domain terms, and fallback bigrams with exact spans."""
    spans: list[TokenSpan] = []
    if not raw_query:
        return spans

    for match in LATIN_TOKEN_RE.finditer(raw_query):
        surface = match.group(0)
        norm = normalize_nfkc_lower(surface)
        if norm:
            spans.append(TokenSpan(surface=surface, normalized=norm, start=match.start(), end=match.end(), kind="latin"))

    for match in CJK_RUN_RE.finditer(raw_query):
        run = match.group(0)
        base_start = match.start()
        matched_positions: set[int] = set()
        for slang in sorted(SLANG_TO_TERMS.keys(), key=len, reverse=True):
            idx = 0
            while True:
                pos = run.find(slang, idx)
                if pos < 0:
                    break
                spans.append(
                    TokenSpan(
                        surface=slang,
                        normalized=slang,
                        start=base_start + pos,
                        end=base_start + pos + len(slang),
                        kind="slang",
                    )
                )
                for offset in range(pos, pos + len(slang)):
                    matched_positions.add(offset)
                idx = pos + len(slang)

        if len(run) <= 2:
            if not matched_positions:
                spans.append(
                    TokenSpan(
                        surface=run,
                        normalized=run,
                        start=base_start,
                        end=base_start + len(run),
                        kind="cjk_word",
                    )
                )
        else:
            for i in range(len(run) - 1):
                if i in matched_positions and (i + 1) in matched_positions:
                    continue
                gram = run[i : i + 2]
                spans.append(
                    TokenSpan(
                        surface=gram,
                        normalized=gram,
                        start=base_start + i,
                        end=base_start + i + 2,
                        kind="cjk_bigram",
                    )
                )

    spans.sort(key=lambda item: (item.start, item.end))
    return spans


def infer_genus_and_group(tokens: list[TokenSpan], raw_query: str) -> tuple[tuple[str, ...], CoralGroupHint, tuple[str, ...]]:
    """Infer coral genus hints, morphological group, and expanded lexical search terms."""
    norm_text = normalize_nfkc_lower(raw_query)
    token_norms = [t.normalized for t in tokens]
    expanded: list[str] = []
    seen_terms: set[str] = set()

    def _add_term(term: str) -> None:
        if term and term not in seen_terms:
            seen_terms.add(term)
            expanded.append(term)

    for t in token_norms:
        _add_term(t)
        if t in SLANG_TO_TERMS:
            for mapped in SLANG_TO_TERMS[t]:
                _add_term(mapped)

    for slang, mapped_terms in SLANG_TO_TERMS.items():
        if slang in norm_text:
            _add_term(slang)
            for mapped in mapped_terms:
                _add_term(mapped)

    genera: list[str] = []
    for genus, aliases in GENUS_SYNONYMS.items():
        if any(alias in norm_text or alias in seen_terms for alias in aliases):
            genera.append(genus.capitalize())
            _add_term(genus)

    group = CoralGroupHint.ANY
    if "sps" in seen_terms or "硬骨" in norm_text:
        group = CoralGroupHint.SPS
    elif "lps" in seen_terms or "大水螅" in norm_text:
        group = CoralGroupHint.LPS
    elif "soft" in seen_terms or "软体" in norm_text:
        group = CoralGroupHint.SOFT
    elif genera:
        sps_genera = {"Acropora", "Montipora", "Stylophora", "Seriatopora"}
        lps_genera = {"Euphyllia", "Goniopora", "Trachyphyllia", "Micromussa", "Catalaphyllia"}
        if any(g in sps_genera for g in genera):
            group = CoralGroupHint.SPS
        elif any(g in lps_genera for g in genera):
            group = CoralGroupHint.LPS
        else:
            group = CoralGroupHint.SOFT

    return tuple(genera), group, tuple(expanded)


def evaluate_tank_viability(tank: TankTelemetry) -> tuple[bool, tuple[str, ...]]:
    """Validate whether tank water parameters fall within marine reef viability envelope."""
    flags: list[str] = []
    if tank.salinity_ppt < 25.0 or tank.salinity_ppt > 40.0:
        flags.append("NON_MARINE_SALINITY")
    if tank.par_umol <= 10.0 or tank.par_umol > 1200.0:
        flags.append("EXTREME_PAR_OUTLIER")
    if tank.alk_dkh < 5.0 or tank.alk_dkh > 14.0:
        flags.append("ALKALINITY_OUT_OF_RANGE")
    if tank.temp_c < 18.0 or tank.temp_c > 31.0:
        flags.append("TANK_TEMP_HAZARD")
    if tank.nitrate_ppm > 40.0:
        flags.append("HIGH_NUTRIENT_STRESS")

    is_viable = "NON_MARINE_SALINITY" not in flags and "TANK_TEMP_HAZARD" not in flags
    return is_viable, tuple(flags)
