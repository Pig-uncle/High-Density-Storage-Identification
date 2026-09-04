from __future__ import annotations

import re
from dataclasses import dataclass


TOKEN_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:mm|cm|m)?\s*[xX×*]\s*\d+(?:\.\d+)?\s*(?:mm|cm|m)?(?:\s*[xX×*]\s*\d+(?:\.\d+)?\s*(?:mm|cm|m)?)?|"
    r"\d+(?:\.\d+)?\s*(?:mm|cm|m|kg|g|t|吨|lb|lbs|p|P|寸|#|号)|"
    r"[A-Za-z]+[-_/]?\d+[A-Za-z0-9-_/]*|"
    r"\d+[A-Za-z]+|"
    r"防爆|铍青铜|紫铜|碳钢|不锈钢|塑柄|木柄|纤维柄|开口|梅花|两用|内六角|十字|一字|吊带|卸扣)"
)


def normalize_text(text: str) -> str:
    text = (text or "").strip()
    text = text.replace("×", "x").replace("*", "x").replace("，", ",")
    return re.sub(r"\s+", "", text)


def normalize_spec_tokens(spec: str) -> list[str]:
    normalized = normalize_text(spec)
    raw_tokens = TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for token in raw_tokens:
        t = token.strip().lower().replace("×", "x")
        t = re.sub(r"\s+", "", t)
        if t and t not in tokens:
            tokens.append(t)
    if not tokens and normalized:
        parts = [p.strip().lower() for p in re.split(r"[,，;；/、\s]+", normalized) if p.strip()]
        for part in parts:
            if part not in tokens:
                tokens.append(part)
    return tokens


@dataclass(frozen=True)
class SpecScore:
    spec: str
    score: float
    matched_tokens: list[str]
    status: str


def score_spec_from_ocr(spec: str, ocr_text: str) -> tuple[float, list[str]]:
    tokens = normalize_spec_tokens(spec)
    if not tokens:
        return 0.0, []
    haystack = normalize_text(ocr_text).lower()
    matched = [token for token in tokens if token in haystack]
    if not matched:
        return 0.0, []
    important = [t for t in tokens if re.search(r"\d|防爆|铍青铜|紫铜|碳钢|不锈钢", t)]
    denominator = max(len(important), 1) if important else len(tokens)
    important_matches = [t for t in matched if t in important] if important else matched
    score = min(1.0, len(important_matches) / denominator)
    return score, matched


def choose_spec(
    candidates: list[tuple[str, float, list[str]]],
    threshold: float,
    ambiguous_margin: float,
) -> SpecScore:
    if not candidates:
        return SpecScore(spec="", score=0.0, matched_tokens=[], status="no_spec_candidates")
    ordered = sorted(candidates, key=lambda item: item[1], reverse=True)
    best_spec, best_score, matched = ordered[0]
    if best_score < threshold:
        return SpecScore(best_spec, best_score, matched, "spec_review_required")
    if len(ordered) > 1 and best_score - ordered[1][1] < ambiguous_margin:
        return SpecScore(best_spec, best_score, matched, "ambiguous_spec")
    return SpecScore(best_spec, best_score, matched, "auto_spec")
