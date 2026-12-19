"""ada.security.guardrails — PII anonymize/re-attach and insight citation checks.

[Intent separation - difference from ada.security.redactor]
    PIIAnonymizer (this file) : BIDIRECTIONAL. preserves mapping -> reattach() possible.
                                 use: mask LLM response with *** before user exposure.
    redactor.redact() : ONE-WAY. no mapping preservation.
                                 use: error logs / auto-patch prompts (debug priority).

    DO NOT merge - reattach breaks. ADR-008 section 4 decision.
    Shared regex: ada.security._pii_patterns (L3.2).

Core functions:
    PIIAnonymizer                  - anonymize->replace->re-attach pipeline
    insight_must_cite(text, ...)  - insight numeric citation enforcement
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import Any

# ADR-008 L3.2: shared PII patterns from single source of truth
from ada.security._pii_patterns import (
    COMMON_PATTERNS as PII_PATTERNS,
)


def _token(kind: str, payload: str) -> str:
    """Deterministic token per PII item. Same input -> same token (for LLM matching)."""
    h = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"<PII:{kind}:{h}>"


# ==============================================================
# 1) PII anonymize / re-attach pipeline
# ==============================================================
class PIIAnonymizer:
    """Mask PII in uploaded DataFrame + free text.

    Example::

        anon = PIIAnonymizer()
        masked_df, masked_text, mapping = anon.anonymize(df, user_intent)
        safe_output = anon.reattach(llm_response, mapping)
    """

    def __init__(self, replacement: str = "***") -> None:
        self.replacement = replacement

    def anonymize_text(self, text: str) -> tuple[str, dict[str, str]]:
        """Replace PII in text with tokens. Returns (safe_text, mapping: token->original)."""
        if not text:
            return text, {}
        mapping: dict[str, str] = {}

        def _sub(kind: str, m) -> str:
            orig = m.group(0)
            tok = _token(kind, orig)
            mapping[tok] = orig
            return tok

        out = text
        for kind, pat in PII_PATTERNS:
            out = pat.sub(lambda m, k=kind: _sub(k, m), out)
        return out, mapping

    def detect_pii_columns(self, df: Any) -> list[str]:
        """Columns in df containing PII."""
        pii_cols: list[str] = []
        try:
            cols = list(df.columns)
        except Exception:
            return pii_cols
        for col in cols:
            try:
                sample = df[col].dropna().astype(str).head(50).tolist()
            except Exception:
                continue
            joined = " ".join(sample)[:5000]
            if any(p.search(joined) for _, p in PII_PATTERNS):
                pii_cols.append(str(col))
        return pii_cols

    def anonymize_df(self, df: Any, pii_columns: Iterable[str] | None = None) -> tuple[Any, dict[str, str]]:
        """Mask PII columns in df. Returns (masked_df, mapping)."""
        if df is None or not hasattr(df, "copy"):
            return df, {}
        cols = list(pii_columns) if pii_columns is not None else self.detect_pii_columns(df)
        if not cols:
            return df, {}
        out = df.copy()
        mapping: dict[str, str] = {}
        for col in cols:
            try:
                series = out[col].astype(str)
            except Exception:
                continue
            new_vals = []
            for val in series:
                masked, m2 = self.anonymize_text(val)
                mapping.update(m2)
                new_vals.append(masked)
            out[col] = new_vals
        return out, mapping

    def anonymize(self, df: Any, text: str) -> tuple[Any, str, dict[str, str]]:
        """Mask df and text simultaneously - unified mapping returned."""
        df_masked, m1 = self.anonymize_df(df)
        text_masked, m2 = self.anonymize_text(text or "")
        mapping = {**m1, **m2}
        return df_masked, text_masked, mapping

    def reattach(self, llm_response: str, mapping: dict[str, str]) -> str:
        """Final *** replacement of PII tokens in LLM response.

        Intent: even if tokens remain in LLM response, PII not exposed.
        Restoring originals forbidden - DoD 'result page shows ***'.
        """
        out = llm_response or ""
        for tok in mapping.keys():
            out = out.replace(tok, self.replacement)
        for _, pat in PII_PATTERNS:
            out = pat.sub(self.replacement, out)
        return out


# ==============================================================
# 2) InsightAgent guardrails (numeric citation + Korean)
# ==============================================================
HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?\s*%?")
# P2: 숫자 사이의 . 는 split 대상 제외 — "0.83" 이 문장 구분자로 오인되지 않도록.
_SENT_SPLIT_RE = re.compile(r"(?<!\d)[.!?](?!\d)\s*")


def insight_must_cite(
    text: str,
    *,
    metric_names: Iterable[str] = (),
    top_features: Iterable[str] = (),
    min_sentences: int = 3,
    max_sentences: int = 5,
    require_metric_keyword: bool = False,
) -> dict[str, Any]:
    """인사이트 검사 — (a) numeric, (b) top feature, (c) 3-5 sentences, (d) Korean.

    Contract: keyword-only default 인자만 추가 허용. 위치 인자 / 반환 키
    변경 금지 (카테고리 핸들러 호환성 보호).

    Args:
        text: 검사할 인사이트 문장.
        metric_names: 문장에 나와야 하는 지표 이름 후보.
        top_features: 문장에 하나는 나와야 하는 주요 피처 이름.
        min_sentences: 최소 문장 수.
        max_sentences: 최대 문장 수.
        require_metric_keyword: True 면 "수치는 있으나 metric_names 와 무관한 숫자"
            도 거부 (P1 보강 옵트인). 기본 False — 기존 호출자 호환.
    """
    text = (text or "").strip()
    violations: list[str] = []

    if not HANGUL_RE.search(text):
        violations.append("한국어 미사용")

    nums = NUM_RE.findall(text)
    if not nums:
        violations.append("수치 미인용 (예: 12%, 0.83)")
    elif require_metric_keyword and metric_names:
        # P1 옵트인: metric 키워드 중 하나라도 텍스트에 나타나야 함 — 의미 없는 숫자 차단
        names = [str(n) for n in metric_names if n]
        lower = text.lower()
        if names and not any(n.lower() in lower for n in names):
            violations.append(f"수치는 있으나 메트릭 키 미인용 (예상 후보: {names[:3]})")

    if top_features:
        feats = [str(f) for f in top_features if f]
        if feats and not any(f in text for f in feats):
            violations.append(f"피처 미인용 (예상 후보: {feats[:3]})")

    # P2 적용: 숫자 사이 . 제외 split (_SENT_SPLIT_RE 정의는 파일 상단)
    sentences = [s for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) < min_sentences:
        violations.append(f"문장 부족 ({len(sentences)}<{min_sentences})")
    elif len(sentences) > max_sentences:
        violations.append(f"문장 초과 ({len(sentences)}>{max_sentences})")

    return {"passed": len(violations) == 0, "violations": violations, "n_sentences": len(sentences)}
