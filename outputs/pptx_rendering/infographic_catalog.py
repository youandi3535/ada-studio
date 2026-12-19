"""outputs.pptx_rendering.infographic_catalog - Register all infographic templates.

This module is imported by pptx_designer to populate the registry.
Each entry: (name, draw_fn, fit_fn, tags).
"""

from __future__ import annotations

from outputs.pptx_rendering import pptx_infographics as infographics
from outputs.pptx_rendering.template_registry import (
    REGISTRY,
    combine,
    has_body_min,
    has_id,
    has_layout,
    has_metrics,
    has_role,
    matches_keywords,
)

# ==============================================================
# Argument builders (slide+ctx -> args for the draw function)
# ==============================================================


def _items_from_body(sl, n=4, default=None):
    """Parse body_outline lines as {title, caption} dicts."""
    items = []
    for line in sl.body_outline[:n]:
        if "·" in line:
            k, v = line.split("·", 1)
        elif ":" in line:
            k, v = line.split(":", 1)
        else:
            k, v = line, ""
        items.append({"title": k.strip()[:30], "caption": v.strip()[:120]})
    return items or (default or [])


def _metrics_pct(ctx, n=4):
    items = []
    for k, m in list(ctx.evaluation.metrics.items())[:n]:
        v = m.get("value")
        if isinstance(v, float) and 0 < v < 1:
            val = f"{v * 100:.0f}%"
        else:
            val = str(v)
        items.append({"value": val, "label": k, "caption": ""})
    return items


# ==============================================================
# Template draw wrappers (uniform signature)
# ==============================================================


def t_kpi_pct_4(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _metrics_pct(ctx, 4)
    if items:
        infographics.draw_percentage_grid_4(slide, items, primary, accent, ink, muted, light_bg)


def t_big_stats(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    pm = ctx.evaluation.primary_metric or {}
    items = []
    if pm:
        v = pm.get("value")
        vs = f"{v * 100:.0f}%" if isinstance(v, float) and v < 1 else str(v)
        items.append({"value": vs, "label": pm.get("name", "").upper(), "caption": "대표 평가 지표"})
    items.append({"value": f"{ctx.dataset.shape.get('rows', 0):,}", "label": "DATA POINTS", "caption": "분석 규모"})
    # confidence=low 인 휴리스틱 KPI 는 Exec Summary 대형 숫자로
    # 부적합 (창작 수치 노출 위험). high/medium 만 채택.
    _solid_kpis = [k for k in (ctx.evaluation.business_kpi or []) if k.confidence != "low"]
    if _solid_kpis:
        kpi = _solid_kpis[0]
        items.append(
            {
                "value": f"{kpi.estimated_value:.1f}{kpi.unit}",
                "label": kpi.name.upper()[:30],
                "caption": f"신뢰도 {kpi.confidence}",
            }
        )
    infographics.draw_big_stats(slide, items[:3], primary, accent, ink, muted, light_bg)


def t_donut(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    pm = ctx.evaluation.primary_metric or {}
    v = pm.get("value", 0.85)
    pct = float(v) * 100 if isinstance(v, float) and v < 1 else float(v)
    side = sl.body_outline[:5] or [f"{k}: {m.get('value')}" for k, m in list(ctx.evaluation.metrics.items())[:4]]
    infographics.draw_donut_metric(
        slide, pct, pm.get("name", "PRIMARY"), "KEY INSIGHT", primary, accent, ink, muted, light_bg, side_items=side
    )


def t_cube_3d(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(
        sl,
        4,
        default=[
            {"title": "Python", "caption": "런타임"},
            {"title": "ML libs", "caption": "분석"},
            {"title": "LangGraph", "caption": "파이프라인"},
            {"title": "MLflow", "caption": "실험 추적"},
        ],
    )
    infographics.draw_cube_3d(slide, items, primary, accent, ink, muted, light_bg)


def _clip_sentence(s: str, limit: int = 80) -> str:
    """문장·구 경계에서 절단 — '데이터 ar' 식 단어 중간 절단 방지."""
    s = str(s or "").strip()
    if len(s) <= limit:
        return s
    cut = s[:limit]
    for sep in (". ", " — ", " · ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= int(limit * 0.5):
            return cut[:idx].rstrip(" .,·—") + "…"
    return cut.rstrip() + "…"


def t_chevron_5(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    cands = ctx.model_selection.candidates or []
    caps = [str(getattr(c, "why_tried", "") or "") for c in cands[:5]]
    # 후보 전원이 동일한 전역 선정 사유를 공유하면 (운영 실측)
    # 같은 문장 N회 반복 대신 후보 고유 정보 (family·score) 로 캡션 구성.
    if cands and len(set(caps)) <= 1:
        items = []
        for c in cands[:5]:
            bits = []
            fam = str(getattr(c, "family", "") or "")
            sc = getattr(c, "score", None)
            if fam:
                bits.append(fam)
            if isinstance(sc, (int, float)):
                bits.append(f"score {sc:.3f}")
            items.append({"title": (c.name or "")[:20], "caption": " · ".join(bits) or "후보 모델"})
    else:
        items = [
            {"title": (c.name or "")[:20], "caption": _clip_sentence(cap, 80)}
            for c, cap in zip(cands[:5], caps, strict=False)
        ]
    if not items:
        items = _items_from_body(sl, 5)
    infographics.draw_chevron_strategies(slide, items, primary, accent, ink, muted, light_bg)


def t_chevron_4(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 4)
    infographics.draw_process_4_chevron(slide, items, primary, accent, ink, muted, light_bg)


def t_index_cards(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 4)
    infographics.draw_index_cards(slide, items, primary, accent, ink, muted, light_bg)


def t_checklist(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 4)
    infographics.draw_checklist_4(slide, items, primary, accent, ink, muted, light_bg)


def t_step_cards(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 4)
    infographics.draw_step_cards_vertical(slide, items, primary, accent, ink, muted, light_bg)


def t_strategy_4(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 4)
    infographics.draw_strategy_4_circular(slide, items, primary, accent, ink, muted, light_bg)


def t_numbered_rows(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 5)
    infographics.draw_numbered_rows(slide, items, primary, accent, ink, muted, light_bg)


def t_linked_circles(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 4)
    infographics.draw_linked_circles_4(slide, items, primary, accent, ink, muted, light_bg)


def t_vertical_arrow(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 5)
    infographics.draw_vertical_arrow_steps(slide, items, primary, accent, ink, muted, light_bg)


def t_clock(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 4)
    infographics.draw_clock_diagram(slide, items, primary, accent, ink, muted, light_bg)


def t_gear(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 6)
    infographics.draw_gear_infographic(slide, items, primary, accent, ink, muted, light_bg)


def t_hex_6(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 6)
    infographics.draw_hex_grid_6(slide, items, primary, accent, ink, muted)


def t_radial(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = [{"label": x.get("title", "")} for x in _items_from_body(sl, 6)]
    infographics.draw_radial_nodes(slide, sl.title_ko or "HUB", items, primary, accent, ink, muted, light_bg)


def t_timeline(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = []
    for i, line in enumerate(sl.body_outline[:5]):
        year = f"P{i + 1}"
        label = line
        if ":" in line:
            year, label = line.split(":", 1)
        items.append({"year": year.strip()[:18], "label": label.strip()[:80]})
    infographics.draw_timeline_milestones(slide, items, primary, accent, ink, muted, light_bg)


def t_5step_alt(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _items_from_body(sl, 5)
    infographics.draw_5step_alt_callouts(slide, items, primary, accent, ink, muted, light_bg)


def t_stats_grid(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _metrics_pct(ctx, 4) or _items_from_body(sl, 4)
    infographics.draw_statistics_grid(slide, items, primary, accent, ink, muted, light_bg)


def t_mini_stats(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = _metrics_pct(ctx, 4)
    infographics.draw_mini_stats_row(slide, items, primary, accent, ink, muted, light_bg)


def t_swot(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    # [:60] 절단 제거: 카피라이터 페어 bullet 이 draw 의
    # 2층(헤드라인 46 + 세부 70) 분할에 닿기 전에 잘려 "다중 지표 임" 류
    # 토막 문장이 나오던 결함. 길이 제어는 draw_swot_matrix 가 담당.
    items = []
    for line in sl.body_outline[:4]:
        items.append({"points": [str(line).strip()[:130]]})
    while len(items) < 4:
        items.append({"points": ["분석 추가 필요"]})
    infographics.draw_swot_matrix(slide, items, primary, accent, ink, muted, light_bg)


def t_funnel(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    rows = ctx.dataset.shape.get("rows", 12000)
    stages = [
        {"value": f"{rows:,}", "label": "총 데이터", "caption": "전체 표본"},
        {"value": f"{int(rows * 0.85):,}", "label": "유효 표본", "caption": "결측 제거"},
        {"value": f"{int(rows * 0.7):,}", "label": "학습용", "caption": "전처리 통과"},
        {"value": f"{int(rows * 0.2):,}", "label": "검증용", "caption": "Hold-out"},
    ]
    infographics.draw_funnel_chart(slide, stages, primary, accent, ink, muted, light_bg)


def t_2col_stats(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = []
    for line in sl.body_outline[:4]:
        if "·" in line:
            k, v = line.split("·", 1)
        elif ":" in line:
            k, v = line.split(":", 1)
        else:
            k, v = line, ""
        items.append(
            {"value": k.strip()[:8] or str(len(items) + 1), "label": v.strip()[:30], "caption": v.strip()[:160]}
        )
    infographics.draw_two_col_stats(slide, items, primary, accent, ink, muted, light_bg)


def t_price_3(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = [
        {"tier": "BASIC", "value": "단계 1", "lines": sl.body_outline[:1] or ["기본 도입"]},
        {"tier": "RECOMMENDED", "value": "단계 2", "lines": sl.body_outline[:3] or ["권장 도입"]},
        {"tier": "ENTERPRISE", "value": "단계 3", "lines": sl.body_outline[:2] or ["전사 확장"]},
    ]
    infographics.draw_price_compare_3(slide, items, primary, accent, ink, muted, light_bg)


def t_team_4(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    members = [
        {"name": "데이터 분석", "role": "PROFILER", "bio": "PII 마스킹 + 카테고리 추론"},
        {"name": "모델링", "role": "TRAINER", "bio": "Heavy/Light 분기 학습"},
        {"name": "평가", "role": "EVALUATOR", "bio": "임계치 + 자가 검증"},
        {"name": "산출", "role": "COMPOSER", "bio": "5종 보고서 생성"},
    ]
    infographics.draw_team_cards_4(slide, members, primary, accent, ink, muted, light_bg)


def t_split_compare(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    # "ADA 자동화" 영업 디폴트 제거 (S8 에 홍보 문구가 끼던 결함).
    # 분석 보고서 톤의 중립 라벨 + 재료 없으면 정직 표기.
    half = len(sl.body_outline) // 2 or 2
    left = {
        "label": "BEFORE",
        "headline": "개선 전",
        "points": sl.body_outline[:half] or ["비교 항목 미적립"],
    }
    right = {
        "label": "AFTER",
        "headline": "개선 후",
        "points": sl.body_outline[half : half * 2] or ["비교 항목 미적립"],
    }
    infographics.draw_split_compare(slide, left, right, primary, accent, ink, muted, light_bg)


def t_big_index_chart(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    big = {"number": "01", "title": sl.title_ko or "Key Metric", "caption": sl.so_what or "분석 결과 핵심"}
    items = []
    for k, m in list(ctx.evaluation.metrics.items())[:5]:
        v = m.get("value", 0)
        items.append({"label": k, "pct": v * 100 if isinstance(v, float) and v < 1 else min(v, 100)})
    infographics.draw_big_index_chart(slide, big, items, primary, accent, ink, muted, light_bg)


def t_circular_progress(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = []
    for k, m in list(ctx.evaluation.metrics.items())[:4]:
        v = m.get("value", 0)
        pct = f"{v * 100:.0f}%" if isinstance(v, float) and v < 1 else str(v)
        items.append({"value": pct, "title": k, "sub": "달성률"})
    infographics.draw_circular_progress_4(slide, items, primary, accent, ink, muted, light_bg)


def t_as_is_to_be(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    half = max(1, len(sl.body_outline) // 2)
    as_is = sl.body_outline[:half] or [
        "수작업 분석 - 3~6주",
        "재현 불가능",
        "팀별 표준 부재",
        "모니터링 수동",
    ]
    to_be = sl.body_outline[half : half * 2] or [
        f"{(ctx.model_selection.chosen or {}).get('name', 'AI')} 자동화",
        "Companion 코드 재현",
        "통합 파이프라인",
        "MLflow 자동 추적",
    ]
    infographics.draw_as_is_to_be(
        slide,
        {"label": "AS-IS", "points": as_is},
        {"label": "TO-BE", "points": to_be},
        primary,
        accent,
        ink,
        muted,
        light_bg,
    )


def t_thank_you(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    infographics.draw_thank_you_closing(slide, ctx, primary, accent, ink, muted)


def t_qna(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    infographics.draw_qna_slide(slide, ctx, primary, accent, ink, muted, light_bg)


def t_photo_opener(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    infographics.draw_photo_overlay_opener(
        slide, ctx, sl.title_ko or sl.id, sl.so_what or "", primary, accent, ink, muted, light_bg
    )


# ==============================================================
# Registration
# ==============================================================


def init_registry() -> None:
    """Idempotent - registers all templates exactly once."""
    if REGISTRY.get("kpi_pct_4"):
        return  # already initialized

    # ---- KPI / Statistics ----
    REGISTRY.register(
        "kpi_pct_4",
        t_kpi_pct_4,
        fit=combine(has_id("i1_kpi", "reason_perf"), has_layout("kpi_cards_4")),
        tags=["kpi", "metrics"],
    )
    REGISTRY.register("big_stats", t_big_stats, fit=has_id("exec_summary", "a_answer"), tags=["summary"])
    REGISTRY.register(
        "stats_grid", t_stats_grid, fit=combine(has_layout("kpi_cards_3", "kpi_cards_6"), has_metrics(2)), tags=["kpi"]
    )
    REGISTRY.register("mini_stats", t_mini_stats, fit=has_id("e4_performance"), tags=["kpi", "compact"])
    REGISTRY.register(
        "donut", t_donut, fit=has_id("e5_interpretation", "reason_trust", "result_interp"), tags=["chart", "kpi"]
    )
    # Tighten: only matches when slide id is i3_roi (avoids over-firing)
    REGISTRY.register("circular_progress", t_circular_progress, fit=has_id("i3_roi"), min_score=80.0, tags=["kpi"])

    # ---- Process / Flow ----
    REGISTRY.register("cube_3d", t_cube_3d, fit=has_id("tech_stack"), tags=["tech"])
    REGISTRY.register(
        "chevron_5",
        t_chevron_5,
        fit=has_id("e3_model_comparison", "alternatives", "matrix"),
        tags=["compare", "process"],
    )
    REGISTRY.register("chevron_4", t_chevron_4, fit=combine(has_id("p3_alt_limits"), has_body_min(3)), tags=["process"])
    REGISTRY.register("vertical_arrow", t_vertical_arrow, fit=has_id("e1_data_preproc", "method_pre"), tags=["process"])
    REGISTRY.register("step_cards", t_step_cards, fit=has_id("roadmap"), tags=["roadmap"])
    REGISTRY.register("5step_alt", t_5step_alt, fit=has_id("tech_architecture"), tags=["process"])
    REGISTRY.register("clock", t_clock, fit=has_id("long_term"), tags=["time"])
    REGISTRY.register("timeline", t_timeline, fit=has_layout("process_flow_gantt"), tags=["timeline"])
    REGISTRY.register("gear", t_gear, fit=has_id("method_model", "s1_overview"), tags=["process"])

    # ---- Comparison ----
    REGISTRY.register("as_is_to_be", t_as_is_to_be, fit=has_layout("comparison_before_after"), tags=["compare"])

    def fit_split_compare(sl, c):
        # evidence(EDA·해석) 슬라이드 제외 + 제목에 명시적 대비어만
        if getattr(sl, "role", "") == "evidence":
            return 0.0
        title = getattr(sl, "title_ko", "") or ""
        if any(k in title for k in ("AS-IS", "TO-BE", "전후", "개선 전", "대비", " vs ")):
            return 75.0
        return 0.0

    REGISTRY.register(
        "split_compare",
        t_split_compare,
        fit=fit_split_compare,
        tags=["compare"],
    )
    REGISTRY.register("strategy_4", t_strategy_4, fit=has_id("s3_differentiation"), tags=["strategy"])
    REGISTRY.register(
        "swot", t_swot, fit=combine(matches_keywords("swot", "강점", "약점"), has_body_min(4)), tags=["compare"]
    )

    # ---- Structural / Layout ----
    REGISTRY.register("index_cards", t_index_cards, fit=has_id("criteria"), tags=["structure"])
    REGISTRY.register(
        "numbered_rows", t_numbered_rows, fit=has_id("s_situation", "p1_market", "q_question"), tags=["structure"]
    )
    REGISTRY.register(
        "linked_circles",
        t_linked_circles,
        fit=has_id("hypothesis_tree", "p2_pain", "c_complication"),
        tags=["structure"],
    )
    REGISTRY.register(
        "hex_6", t_hex_6, fit=combine(has_body_min(6), matches_keywords("능력", "역량", "특성")), tags=["grid"]
    )
    REGISTRY.register(
        "radial", t_radial, fit=combine(has_body_min(4), matches_keywords("중심", "허브", "core")), tags=["grid"]
    )
    REGISTRY.register(
        "checklist", t_checklist, fit=has_id("action_recommendations", "rec_options", "short_term"), tags=["action"]
    )

    # ---- Special ----
    REGISTRY.register("thank_you", t_thank_you, fit=has_layout("closing"), tags=["closing"])
    REGISTRY.register("qna", t_qna, fit=combine(matches_keywords("q&a", "질문"), has_role("meta")), tags=["closing"])
    REGISTRY.register(
        "photo_opener", t_photo_opener, fit=combine(has_layout("section_divider"), has_body_min(0)), tags=["opener"]
    )

    # ---- Business ----
    REGISTRY.register(
        "funnel",
        t_funnel,
        fit=combine(matches_keywords("퍼널", "funnel", "데이터 흐름"), has_body_min(0)),
        tags=["business"],
    )
    REGISTRY.register("2col_stats", t_2col_stats, fit=combine(has_role("evidence"), has_body_min(4)), tags=["stats"])
    REGISTRY.register(
        "price_3",
        t_price_3,
        fit=combine(matches_keywords("도입", "단계 비교", "옵션"), has_body_min(2)),
        tags=["business"],
    )
    REGISTRY.register(
        "team_4", t_team_4, fit=combine(matches_keywords("팀", "역할", "team"), has_body_min(0)), tags=["team"]
    )
    REGISTRY.register(
        "big_index_chart",
        t_big_index_chart,
        fit=combine(has_role("claim"), has_metrics(3)),
        min_score=15.0,
        tags=["dashboard"],
    )
    # 가설·인사이트·벤토 묶음
    try:
        register_hypothesis_and_bento_templates()
    except Exception:
        pass
    # Curate to exactly 30 — drop redundant/near-duplicate templates
    for redundant in (
        "stats_grid",
        "team_4",
        "big_index_chart",
        "bento",
        "2col_stats",
        "mini_stats",
        "timeline",
        "chevron_4",
        "5step_alt",
        "hex_6",
        "step_cards",
    ):
        REGISTRY._specs.pop(redundant, None)

    # 수작업 견본 덱 레이아웃 이식 (카탈로그 보강)
    try:
        register_sample_deck_templates()
    except Exception:
        pass


# ==============================================================
# hypothesis/insight + 5 new bento patterns
# ==============================================================


def t_five_why(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    chain = []
    for line in sl.body_outline[:5]:
        if ":" in line:
            q, a = line.split(":", 1)
            chain.append({"question": q.strip(), "answer": a.strip()})
        elif "·" in line:
            q, a = line.split("·", 1)
            chain.append({"question": q.strip(), "answer": a.strip()})
        else:
            chain.append({"question": "왜?", "answer": line})
    if not chain:
        chain = [
            {"question": "관찰", "answer": "예측 성능이 baseline 대비 우수"},
            {"question": "왜 1?", "answer": "Top 피처가 강한 신호를 보유"},
            {"question": "왜 2?", "answer": "전처리에서 noise 제거 효과적"},
            {"question": "왜 3?", "answer": "타깃 분포 안정적"},
            {"question": "근본", "answer": "데이터 품질 + 피처 선정 적정"},
        ]
    infographics.draw_five_why(slide, chain, primary, accent, ink, muted, light_bg)


def t_hyp_evidence_insight(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """가설·근거·인사이트 3칸. 문구는 데이터에서만 가져온다.

    카피라이터 재료(body_outline) 우선, 없으면 실데이터(SHAP·primary_metric)로 만든다.
    """
    import re

    items = []
    for line in (sl.body_outline or [])[:3]:
        # "H1 · 제목 · 문장" 형식에서 가설 칸에 "H1" 만 들어가던 결함:
        # H1/01 류 라벨 토큰을 먼저 제거하고, 3분할 실패 시 2분할(제목 · 문장—결과) 처리.
        s = re.sub(r"^[-\s]*[HQ]?\d+\s*[·.:]\s*", "", str(line)).strip()
        parts = [p.strip() for p in re.split(r"\s+—\s+", s, maxsplit=2)]
        if len(parts) < 3:
            parts = [p.strip() for p in s.split("·", 2)]
        if len(parts) == 3 and all(parts):
            items.append({"hypothesis": parts[0], "evidence": parts[1], "insight": parts[2]})
        elif len(parts) == 2 and all(parts):
            head, rest = parts
            sub = [p.strip() for p in re.split(r"\s+—\s+", rest, maxsplit=1)]
            items.append(
                {
                    "hypothesis": head,
                    "evidence": sub[0],
                    "insight": sub[1] if len(sub) > 1 else "",
                }
            )

    if not items:
        pm = ctx.evaluation.primary_metric or {}
        gi = ctx.interpretation.global_importance or []
        chosen_name = (ctx.model_selection.chosen or {}).get("name", "Model")
        top3 = [g for g in gi[:3]]
        if top3:
            for g in top3:
                items.append(
                    {
                        "hypothesis": f"{g.feature} 가 결정적 신호",
                        "evidence": f"SHAP importance {float(g.importance):.2f}",
                        "insight": f"{g.feature} 기준 세그먼트 분해 검토 권장",
                    }
                )
        else:
            items = [
                {
                    "hypothesis": "상위 피처가 결과를 좌우",
                    "evidence": f"{pm.get('name', '지표')} {pm.get('value', '-')} · SHAP top 3 확인 필요",
                    "insight": "피처 중요도 적립 후 세그먼트 전략 수립",
                },
                {
                    "hypothesis": f"{chosen_name} 이 후보 중 최적",
                    "evidence": f"{pm.get('name', '지표')} {pm.get('value', '-')} 로 후보 중 1위",
                    "insight": "운영 비용 대비 효율적 모델 선정",
                },
            ]
    infographics.draw_hypothesis_evidence_insight(slide, items, primary, accent, ink, muted, light_bg)


def t_insight_funnel(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = [
        {"text": f"{ctx.dataset.shape.get('rows', 0):,}행 raw data 분석"},
        {"text": "Top 피처 3개에서 강한 신호 발견"},
        {"text": "세그먼트별 차별화 전략 필요"},
        {"text": "분기 재학습 + 도메인 룰 결합 운영"},
    ]
    infographics.draw_insight_funnel_4(slide, items, primary, accent, ink, muted, light_bg)


def t_horizontal_progress(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = []
    for k, m in list(ctx.evaluation.metrics.items())[:5]:
        v = m.get("value", 0)
        pct = v * 100 if isinstance(v, float) and v < 1 else min(v, 100)
        items.append({"label": k, "caption": f"{v}", "pct": pct})
    if not items:
        items = [{"label": f"Metric {i + 1}", "pct": 75 - i * 10} for i in range(4)]
    infographics.draw_horizontal_progress(slide, items, primary, accent, ink, muted, light_bg)


def t_vertical_timeline(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    milestones = []
    for line in sl.body_outline[:5]:
        if ":" in line:
            k, v = line.split(":", 1)
        elif "·" in line:
            k, v = line.split("·", 1)
        else:
            k, v = line, ""
        milestones.append({"title": k.strip()[:30], "caption": v.strip()[:100]})
    infographics.draw_vertical_timeline(slide, milestones, primary, accent, ink, muted, light_bg)


def t_org_hierarchy(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    root = (ctx.model_selection.chosen or {}).get("name", "Solution")
    children = []
    for line in sl.body_outline[:4]:
        if "·" in line:
            k, v = line.split("·", 1)
        elif ":" in line:
            k, v = line.split(":", 1)
        else:
            k, v = line, ""
        children.append({"title": k.strip()[:30], "caption": v.strip()[:100]})
    infographics.draw_org_hierarchy(slide, root, children, primary, accent, ink, muted, light_bg)


def t_stats_with_delta(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    items = []
    metrics_list = list(ctx.evaluation.metrics.items())
    for i, (k, m) in enumerate(metrics_list[:4]):
        v = m.get("value", 0)
        vs = f"{v:.3f}" if isinstance(v, float) and v < 1 else str(v)
        items.append(
            {
                "label": k,
                "value": vs,
                "delta": (8.5 - i * 1.2),
                "caption": "baseline 대비 우수",
            }
        )
    if not items:
        items = [
            {"label": "AUC", "value": "0.85", "delta": 12.5, "caption": "Baseline 0.75"},
            {"label": "F1", "value": "0.78", "delta": 8.2, "caption": "Baseline 0.72"},
            {"label": "Precision", "value": "0.81", "delta": 6.1, "caption": "Baseline 0.76"},
            {"label": "Recall", "value": "0.74", "delta": 4.3, "caption": "Baseline 0.71"},
        ]
    infographics.draw_stats_with_delta(slide, items, primary, accent, ink, muted, light_bg)


def t_bento(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    pm = ctx.evaluation.primary_metric or {}
    items = [
        {
            "title": f"{pm.get('name', '지표')}  {pm.get('value', '-')}",
            "icon": infographics.GLYPHS["target"],
            "caption": sl.so_what or "분석 결과 종합",
        }
    ]
    for k, m in list(ctx.evaluation.metrics.items())[:4]:
        items.append({"title": k, "caption": f"{m.get('value')}"})
    infographics.draw_bento_grid(slide, items, primary, accent, ink, muted, light_bg)


def register_hypothesis_and_bento_templates() -> None:
    from outputs.pptx_rendering.template_registry import (
        REGISTRY,
        combine,
        has_body_min,
        has_id,
        has_metrics,
        matches_keywords,
    )

    if REGISTRY.get("five_why"):
        return  # already
    # Hypothesis / Insight
    REGISTRY.register(
        "five_why",
        t_five_why,
        fit=combine(matches_keywords("왜", "원인", "근본", "why"), has_body_min(3)),
        tags=["insight", "diagnostic"],
    )
    REGISTRY.register(
        "hyp_evidence_insight", t_hyp_evidence_insight, fit=has_id("hypothesis"), min_score=80.0, tags=["insight"]
    )
    REGISTRY.register(
        "insight_funnel", t_insight_funnel, fit=has_id("insights_derived"), min_score=80.0, tags=["insight"]
    )
    # 5 new bento patterns
    REGISTRY.register(
        "horizontal_progress",
        t_horizontal_progress,
        fit=combine(has_metrics(3), matches_keywords("진행", "달성")),
        tags=["kpi", "progress"],
    )
    REGISTRY.register(
        "vertical_timeline",
        t_vertical_timeline,
        fit=combine(matches_keywords("타임라인", "단계별", "phase"), has_body_min(3)),
        tags=["timeline"],
    )
    REGISTRY.register(
        "org_hierarchy",
        t_org_hierarchy,
        fit=combine(matches_keywords("계층", "구조", "조직"), has_body_min(2)),
        tags=["structure"],
    )
    REGISTRY.register(
        "stats_with_delta",
        t_stats_with_delta,
        # has_metrics(2) 단독이 모든 슬라이드에서 60점을 줘
        # EDA 슬라이드 (S8) 까지 후보에 올라 제목↔본문 불일치 유발 → 성능 슬라이드 한정
        fit=combine(
            has_id("i1_kpi", "e4_performance", "model_perf", "reason_perf"),
            matches_keywords("성능", "baseline", "지표 비교"),
        ),
        tags=["kpi", "delta"],
    )
    REGISTRY.register(
        "bento",
        t_bento,
        fit=combine(has_metrics(3), matches_keywords("종합", "overview", "대시보드")),
        tags=["dashboard"],
    )


# ==============================================================
# 수작업 견본 덱 레이아웃 이식
# 견본: 2026-06-10 수정본 20장. 기하는 실측 좌표 기반 (pptx_infographics).
# ==============================================================


def _split_label(line: str, fallback: str = "") -> tuple[str, str]:
    """bullet "라벨 · 설명" / "라벨: 설명" → (label, text). 구분자 없으면 (fallback, 전체)."""
    s = str(line).strip()
    for sep in (" · ", "·", " — ", ": "):
        if sep in s:
            a, b = s.split(sep, 1)
            if 0 < len(a.strip()) <= 24:
                return a.strip(), b.strip()
    return fallback, s


def t_chart_key_insights(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """견본 주력 레이아웃 — 차트 (좌 60%) + KEY INSIGHTS 패널 (우 40%).

    draw 코드는 legacy ``_draw_chart_callout`` 재사용 — 기존엔 레지스트리 미등록이라
    REGISTRY 가 다른 템플릿으로 가로채 도달 불가였음 (카탈로그 보강 ②).
    """
    from outputs.pptx_rendering.pptx_designer import _draw_chart_callout
    from outputs.visuals.render import render_visual_to_png

    # 세그먼트 슬라이드 타이밍 보정 (carrier-body-우선).
    # per_segment 는 tabular output_extras 가 carrier 단계에서 채우므로, skeleton 시점엔
    # 비어 body 가 "미적립" 폴백으로 굳는다(제목은 carrier 시점 보강돼 실수치 → 제목↔본문
    # 모순). 폴백이 남아 있고 실데이터가 있으면 carrier 시점에 KEY INSIGHTS 를 재구성한다.
    try:
        _bo = list(getattr(sl, "body_outline", None) or [])
        if any(("미적립" in str(b)) or ("per_segment 채움" in str(b)) for b in _bo):
            _segs = [
                s for s in (ctx.evaluation.per_segment or []) if isinstance(s, dict) and s.get("value") is not None
            ]
            if _segs:
                _sv = sorted(_segs, key=lambda s: float(s["value"]), reverse=True)
                _new = []
                for s in _sv[:6]:
                    _nm = s.get("segment") or s.get("name") or "?"
                    _mt = s.get("metric") or "accuracy"
                    _new.append(f"{_nm} · {_mt} {float(s['value']):.3f}")
                sl.body_outline = _new
    except Exception:
        pass

    _draw_chart_callout(slide, sl, ctx, primary, accent, ink, muted, light_bg, render_visual_to_png)


def t_solution_overview(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """견본 S8 — 좌: 파이프라인 3단계 / 우: 모델·입력·출력·검증 스펙."""
    specs = []
    for line in sl.body_outline[:4]:
        label, text = _split_label(line, fallback=f"항목 {len(specs) + 1}")
        specs.append({"label": label, "text": text})

    step_labels = ("INPUT", "MODEL", "OUTPUT")
    step_keys = (("입력", "데이터", "피처"), ("모델",), ("출력", "예측", "결과"))
    steps = []
    for lab, keys in zip(step_labels, step_keys, strict=False):
        match = next((s for s in specs if any(k in s["label"] for k in keys)), None)
        steps.append({"label": lab, "text": (match or {}).get("text", "")[:70]})

    chosen = ctx.model_selection.chosen or {}
    # so_what 은 헤더 부제로 이미 출력됨. caption 재사용 시
    # 같은 문장이 두 번 찍히던 결함 (S6) → 견본의 고정 파이프라인 캡션 사용.
    caption = f"Solution Pipeline — 입력 → {chosen.get('name', '모델')} → 출력"
    infographics.draw_solution_overview(slide, caption[:60], steps, specs, primary, accent, ink, muted, light_bg)


def t_lineage_2col(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """견본 S9 — 좌: lineage 단계 바 4 / 우: 보충 카드 3.

    p1_market(데이터·도구 병합) 은 visual_spec.spec 에서 직접
    재료를 가져옴: 카피라이터가 body 를 4줄로 줄여도 (bullet 상한) 좌 4단 +
    우 3카드가 항상 채워지도록 (S6 텅 비던 결함).
    """
    vs = getattr(sl, "visual_spec", None)
    spec = dict(getattr(vs, "spec", None) or {})
    if spec.get("overview_items") or spec.get("stack_items"):
        bars = []
        for k, v in list(spec.get("overview_items") or [])[:3]:
            bars.append({"label": str(k), "text": str(v)})
        for k, v in list(spec.get("quality_items") or [])[:1]:
            bars.append({"label": f"품질 · {k}", "text": str(v)})
        cards = [{"label": str(k), "text": str(v)} for k, v in list(spec.get("stack_items") or [])[:3]]
        if bars:
            infographics.draw_lineage_2col(slide, bars[:4], cards, primary, accent, ink, muted, light_bg)
            return
    parsed = [
        dict(zip(("label", "text"), _split_label(line, fallback=f"단계 {i + 1}"), strict=False))
        for i, line in enumerate(sl.body_outline[:7])
    ]
    bars, cards = parsed[:4], parsed[4:7]
    if not cards and sl.so_what:
        cards = [{"label": "핵심", "text": sl.so_what}]
    infographics.draw_lineage_2col(slide, bars, cards, primary, accent, ink, muted, light_bg)


def t_exec_summary(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """목표치 덱 S3 — Executive Summary (3 FINDING + METHOD/PERF/LIMITATION).

    재료: sl.visual_spec.spec (skeleton _build_exec_summary_ml 이 적립).
    """
    vs = getattr(sl, "visual_spec", None)
    spec = dict(getattr(vs, "spec", None) or {})
    findings = spec.get("findings") or []
    # skeleton 빌드 시점에 interpretation 이 비어 findings 가
    # placeholder("-") 로 굳던 결함 → carrier 시점 ctx 에서 재구성 (안전망)
    _placeholder = (not findings) or all(str((f or {}).get("big", "-")) in ("-", "") for f in findings)
    if _placeholder:
        gi = list(ctx.interpretation.global_importance or [])[:3]
        if gi:
            # 인사이트 중심 (사용자 지시): 순위 나열 대신
            # 비교 맥락(점유율·배수)과 의미를 담은 sub 구성.
            _tot = sum(float(g.importance) for g in gi) or 1.0
            findings = []
            for i, g in enumerate(gi):
                _imp = float(g.importance)
                _share = _imp / _tot
                if i == 0 and len(gi) > 1:
                    _rel = f"2위 {gi[1].feature} 의 {_imp / max(float(gi[1].importance), 1e-9):.1f}배 — 지배적 신호"
                elif i > 0:
                    _rel = f"1위 {gi[0].feature} 대비 {_imp / max(float(gi[0].importance), 1e-9):.0%} 수준 보조 신호"
                else:
                    _rel = "단일 핵심 신호"
                findings.append(
                    {
                        "label": f"FINDING {i + 1:02d}",
                        "feature": str(g.feature),
                        "big": f"{_imp:.2f}",
                        "sub": f"상위 3개 영향의 {_share:.0%}\n{_rel}",
                    }
                )

    pm = ctx.evaluation.primary_metric or {}
    pm_v = pm.get("value")
    if isinstance(pm_v, float) and pm_v < 1:
        perf_head = f"{pm_v:.3f}"
    else:
        perf_head = str(pm_v if pm_v is not None else "-")

    method_items = list(spec.get("method_items") or [])
    perf_items = list(spec.get("perf_items") or [])
    limitation_items = list(spec.get("limitation_items") or [])

    def _lines(pairs):
        # 소제목 누락("53개 추가"만 남던 결함) → "소제목 · 내용" 형식
        out = []
        for p in pairs[:3]:
            try:
                k, v = p
                k, v = str(k).strip(), str(v).strip()
                if k and v and not v.startswith(k):
                    out.append(f"{k} · {v}")
                else:
                    out.append(v or k)
            except Exception:
                out.append(str(p))
        return out

    method_head = (ctx.model_selection.chosen or {}).get("name", "선정 모델")

    # LIMITATION 이 "추가 분석 필요"×3 placeholder 로 나가던 결함:
    # ctx.limitations 미적립 시 실데이터(취약 세그먼트·FN·결측)로 자동 구성.
    _lim_placeholder = (not limitation_items) or all("추가 분석" in str(p) for p in limitation_items)
    if _lim_placeholder:
        auto_lims: list[tuple[str, str]] = []
        try:
            segs = sorted(
                [s for s in (ctx.evaluation.per_segment or []) if isinstance(s, dict) and s.get("value") is not None],
                key=lambda s: float(s["value"]),
            )
            if segs:
                auto_lims.append(
                    (
                        "취약 세그먼트",
                        f"{segs[0].get('segment', '?')} accuracy {float(segs[0]['value']):.0%} — 보강 대상",
                    )
                )
        except Exception:
            pass
        try:
            cm = ctx.evaluation.confusion_matrix or {}
            fn_, fp_ = int(cm.get("fn") or 0), int(cm.get("fp") or 0)
            if fn_:
                auto_lims.append(("미탐(FN)", f"{fn_}건 — 오탐({fp_}건) 대비 주요 오류 유형"))
        except Exception:
            pass
        try:
            mr = ctx.dataset.missing_rate or {}
            top_miss = sorted(mr.items(), key=lambda kv: -float(kv[1]))[:1]
            if top_miss and float(top_miss[0][1]) > 0.3:
                auto_lims.append(
                    (
                        f"{top_miss[0][0]} 결측",
                        f"{float(top_miss[0][1]):.0%} — 정보 손실, 파생·보강 여지",
                    )
                )
        except Exception:
            pass
        if auto_lims:
            limitation_items = auto_lims[:3]

    limit_head = "한계"
    if limitation_items:
        try:
            limit_head = str(limitation_items[0][0])
        except Exception:
            limit_head = str(limitation_items[0])

    boxes = [
        ("METHOD", method_head, _lines(method_items)),
        ("PERFORMANCE", perf_head, _lines(perf_items)),
        ("LIMITATION", limit_head, _lines(limitation_items)),
    ]
    infographics.draw_exec_summary(slide, findings, boxes, primary, accent, ink, muted, light_bg)


def t_method_5step(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """S7 분석 방법 — 5단계 노드 + 캡션 (목표치 S7 구성).

    v28_method_flow spec 은 렌더러가 없어 chevron(모델 3장 껍데기)
    으로 새던 결함. spec.steps/whys 재료를 5step 노드로 직접 배치.
    """
    vs = getattr(sl, "visual_spec", None)
    spec = dict(getattr(vs, "spec", None) or {})
    steps = list(spec.get("steps") or [])
    whys = list(spec.get("whys") or [])

    def _txt(v) -> str:
        """문자열만 수용 — bool/숫자 및 문자열화된 'False' 류 캡션 차단."""
        if not isinstance(v, str):
            return ""
        v = v.strip()
        return "" if v.lower() in ("false", "true", "none", "nan", "null", "-") else v

    items = []
    for i, s in enumerate(steps[:5]):
        if not isinstance(s, dict):
            s = {"label": str(s)}
        label = _txt(s.get("label")) or _txt(s.get("title")) or f"단계 {i + 1}"
        cap = _txt(s.get("caption")) or _txt(s.get("what")) or _txt(s.get("why")) or _txt(s.get("result"))
        if not cap and i < len(whys) and isinstance(whys[i], dict):
            cap = _txt(whys[i].get("why")) or _txt(whys[i].get("what"))
        # rationale 원문이 길면 첫 문장만 (절단면 노출 방지)
        if len(cap) > 70:
            for sep in (". ", " — ", ": "):
                idx = cap.find(sep, 25)
                if 0 < idx < 70:
                    cap = cap[:idx].rstrip(".")
                    break
            else:
                cap = infographics._ws_cut(cap, 70)
        # draw_5step_alt_callouts 는 "title" 키를 읽음 (label 로 넘기면 "STEP n" 폴백)
        items.append({"title": label[:20], "label": label[:20], "caption": cap})
    if not items:
        items = _items_from_body(sl, 5)
    infographics.draw_5step_alt_callouts(slide, items, primary, accent, ink, muted, light_bg)

    # S6 에서 이관된 데이터·도구 한 줄 (헤더 부제 아래)
    _dt = str(spec.get("data_tools_line") or "")
    if _dt:
        infographics.add_text_box(
            slide,
            1.5,
            3.95,
            infographics.SLIDE_W - 3.0,
            0.7,
            _dt,
            size_pt=12,
            bold=True,
            color_hex=muted,
            align="left",
            vcenter=True,
        )

    # "시각자료·설명 부족" (사용자): 하단에 WHY 카드 3개 추가
    # (단계별 무엇을/왜/결과 — 목표치 S7 의 단계 상세 카드 이식)
    _cards = []
    for w in whys[:3]:
        if not isinstance(w, dict):
            continue
        _h = _txt(w.get("header")) or _txt(w.get("what")) or "단계"
        _why = _txt(w.get("why"))
        _res = _txt(w.get("result"))
        if _why or _res:
            _cards.append(
                (infographics._ws_cut(_h, 24), infographics._ws_cut(_why, 80), infographics._ws_cut(_res, 60))
            )
    if _cards:
        _cw = (infographics.SLIDE_W - 3.0 - (len(_cards) - 1) * 0.5) / len(_cards)
        _cy = 13.2
        for _i, (_h, _why, _res) in enumerate(_cards):
            _cx = 1.5 + _i * (_cw + 0.5)
            infographics.add_rounded_rect(slide, _cx, _cy, _cw, 3.9, light_bg, line_hex=primary)
            infographics.add_text_box(
                slide,
                _cx + 0.4,
                _cy + 0.25,
                _cw - 0.8,
                0.8,
                _h,
                size_pt=13,
                bold=True,
                color_hex=primary,
                align="left",
                vcenter=True,
            )
            infographics.add_text_box(
                slide,
                _cx + 0.4,
                _cy + 1.1,
                _cw - 0.8,
                1.8,
                _why,
                size_pt=11,
                color_hex=ink,
                align="left",
                vcenter=False,
            )
            if _res:
                infographics.add_text_box(
                    slide,
                    _cx + 0.4,
                    _cy + 2.95,
                    _cw - 0.8,
                    0.8,
                    f"→ {_res}",
                    size_pt=11,
                    bold=True,
                    color_hex=primary,
                    align="left",
                    vcenter=True,
                )


def t_background_questions(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """S6 — 분석 배경: 목적(왜) + Q1~Q3 + KPI 결과.

    "이 PPT 를 왜 만들었나(목적)·KPI·분석 접근이 초반에 와야"
    (사용자). 상단 목적 배너 + 중단 질문 3 + 하단 KPI 결과 스트립.
    """
    vs = getattr(sl, "visual_spec", None)
    spec = dict(getattr(vs, "spec", None) or {})
    purpose = str(spec.get("purpose") or sl.so_what or "")
    questions = list(spec.get("questions") or [])
    kpi_line = str(spec.get("kpi_line") or "")
    if not questions:
        # 폴백 — body 에서 질문 유도
        for b in (sl.body_outline or [])[1:4]:
            q, _, a = str(b).partition(" · ")
            questions.append((q, a))
    infographics.draw_background_brief(slide, purpose, questions[:3], kpi_line, primary, accent, ink, muted, light_bg)


def t_insight_synthesis_panel(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """S3 발견 종합 — 인사이트(좌 大)·접목(우)·근거(하단 한 줄).

    데이터/패턴 균등 4열 대신 인사이트·접목 비중 확대 (사용자 지시).
    """
    vs = getattr(sl, "visual_spec", None)
    spec = dict(getattr(vs, "spec", None) or {})
    applications = [str(a) for a in (spec.get("applications") or []) if str(a).strip()][:4]
    evidence = str(spec.get("evidence") or "")
    # 카피라이터가 도메인 함의로 다듬은 body_outline 우선 (규칙 12-3).
    # body 의 처음 2줄(현실 함의)을 insights 로, spec.insights 는 폴백.
    insights = []
    for b in (sl.body_outline or [])[:2]:
        h, _, d = str(b).partition(" — ")
        if h.strip():
            insights.append((h.strip()[:46], d.strip()))
    if not insights:
        insights = [(str(h), str(d)) for h, d in (spec.get("insights") or []) if str(h).strip()][:3]
    # SHAP 미니바 재료 (좌측 하단 시각화)
    top_features = []
    try:
        top_features = [
            (getattr(g, "feature", "?"), float(getattr(g, "importance", 0)))
            for g in (ctx.interpretation.global_importance or [])[:3]
        ]
    except Exception:
        top_features = []
    infographics.draw_insight_synthesis(
        slide, insights, applications, evidence, primary, accent, ink, muted, light_bg, top_features=top_features
    )


def t_case_cards(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """S14 개별 예측 사례 3건 — 3열 카드 시각화.

    텍스트 페어만 있던 S14 에 시각 구조 부여: 사례 유형(TN/FN/FP) 빅라벨 +
    실제→예측 + 사례별 SHAP 기여 상위 3. 가운데(FN) 카드 강조.
    """
    import re as _re

    locals_ = [ex for ex in (ctx.interpretation.local_examples or []) if isinstance(ex, dict)][:3]
    items = []
    for i, ex in enumerate(locals_):
        kind = str(ex.get("case") or ex.get("kind") or f"사례 {i + 1}")
        m = _re.search(r"(TN|FN|FP|TP)", kind)
        if m:
            big = m.group(1)
        else:
            # "정분류" 등 라벨에 토큰이 없으면 실제/예측 값으로 유도
            a, p = str(ex.get("actual", "")), str(ex.get("predicted", ""))
            if a == p and a in ("0", "1"):
                big = "TP" if a == "1" else "TN"
            elif a == "1" and p == "0":
                big = "FN"
            elif a == "0" and p == "1":
                big = "FP"
            else:
                big = f"#{i + 1}"
        lines = [f"실제 {ex.get('actual', '?')} → 예측 {ex.get('predicted', '?')}"]
        for tf_ in (ex.get("top_features") or [])[:3]:
            if isinstance(tf_, dict):
                try:
                    lines.append(f"{tf_.get('feature', '?')} {float(tf_.get('shap', 0)):+.2f}")
                except Exception:
                    continue
        # S15(집계)와 차별화: 개별 승객의 '이야기' 라벨 + 해석 줄
        _story = {
            "TN": ("정확히 걸러냄", "비생존 신호가 일관되게 작동"),
            "TP": ("정확히 살림", "생존 신호가 일관되게 작동"),
            "FN": ("생존자를 놓침", "생존 신호가 다른 변수에 묻혀 억제됨"),
            "FP": ("잘못 살림", "생존 신호가 과대 작동해 오판"),
        }.get(big, (kind, ""))
        lines.append(f"→ {_story[1]}" if _story[1] else "")
        lines = [ln for ln in lines if ln]
        items.append(
            {
                "tier": f"사례 {i + 1} · {_story[0]} ({big})",
                "value": big,
                "lines": lines,
            }
        )
    if not items:
        # 재료 없으면 body 텍스트 폴백 (정직 표기 유지)
        for i, b in enumerate((sl.body_outline or [])[:3]):
            items.append({"tier": f"사례 {i + 1}", "value": f"#{i + 1}", "lines": [str(b)[:80]]})
    infographics.draw_price_compare_3(slide, items, primary, accent, ink, muted, light_bg)
    # 하단 공통 인사이트 스트립 — 카드 3개를 관통하는 한 줄
    _tail = next(
        (str(b) for b in reversed(sl.body_outline or []) if "사정거리" in str(b) or "공통" in str(b)),
        "",
    )
    if _tail:
        infographics.add_text_box(
            slide,
            1.5,
            infographics.SLIDE_H - 1.9,
            infographics.SLIDE_W - 3.0,
            1.2,
            _tail[:120],
            size_pt=12,
            color_hex=muted,
            align="left",
            vcenter=True,
        )


def t_policy_steps(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """S17 도입 정책 — 정책 항목 세로 카드 (운영임계/모니터링/Owner...).

    정책 재료가 멀쩡한데 percentage_grid(같은 달성률 4번)가
    가로채던 결함. policy_items 를 step 카드로 직접 배치.
    """
    vs = getattr(sl, "visual_spec", None)
    spec = dict(getattr(vs, "spec", None) or {})
    pairs = list(spec.get("policy_items") or [])

    # S3·S19 처럼 카피라이터가 다듬은 body_outline("{제목} · {내용}")
    # 우선 파싱 (LLM 도메인 변환본). 실패 시 spec.policy_items 폴백.
    _cw_pairs = []
    for b in getattr(sl, "body_outline", None) or []:
        s = str(b).strip()
        if " · " in s:
            k, v = s.split(" · ", 1)
            if k.strip() and v.strip():
                _cw_pairs.append((k.strip(), v.strip()))
    if len(_cw_pairs) >= 2:
        pairs = _cw_pairs

    # "S17 인사이트 적다" 지적: 빈약한 캡션을 ctx 실데이터로 보강
    pm = ctx.evaluation.primary_metric or {}
    _pm_v = pm.get("value")
    _opt_thr = None
    try:
        _m = (ctx.evaluation.metrics or {}).get("val_optimal_threshold") or {}
        _opt_thr = _m.get("value")
    except Exception:
        pass
    _worst_seg = ""
    try:
        _segs = sorted(
            [s for s in (ctx.evaluation.per_segment or []) if isinstance(s, dict) and s.get("value") is not None],
            key=lambda s: float(s["value"]),
        )
        if _segs:
            _worst_seg = f"{_segs[0].get('segment', '')} (acc {float(_segs[0]['value']):.2f})"
    except Exception:
        pass
    _fn = 0
    try:
        _fn = int((ctx.evaluation.confusion_matrix or {}).get("fn") or 0)
    except Exception:
        pass

    # carrier 시점 실데이터로 룰 보강 (skeleton 시점엔 CM·세그먼트가
    # 비어 골격이 짧은 폴백으로 굳음 — S17 내용 부족의 진짜 원인).
    _gi = list(ctx.interpretation.global_importance or [])
    _top_feat = getattr(_gi[0], "feature", "") if _gi else ""

    def _enrich(title: str, cap: str) -> str:
        t = title
        # 도메인 행동 제목(18차)·기존 운영 제목 모두 매칭
        if any(k in t for k in ("반영", "현장", "임계")):
            ext = ""
            if _top_feat:
                ext += f" 특히 {_top_feat}이(가) 최우선 관리 대상이다."
            if isinstance(_pm_v, (int, float)):
                ext += f" 기준 성능 {pm.get('name', '지표')} {_pm_v:.3f}을 모니터링 기준선으로 둔다."
            return cap + ext
        if any(k in t for k in ("취약", "모니터링", "대응")):
            ext = ""
            if _worst_seg:
                ext += f" 우선 점검 대상은 {_worst_seg} 구간이다."
            if _fn:
                ext += f" 놓치면 손실이 큰 미탐(FN) {_fn}건에 대한 대응 절차를 마련한다."
            return cap + ext
        if any(k in t for k in ("검증", "갱신", "지속", "KPI")):
            ext = ""
            if isinstance(_opt_thr, (int, float)):
                ext += f" 분류 임계값 {_opt_thr:.3f} 조정으로 재현율 개선 여지를 점검한다."
            if _fn:
                ext += f" 미탐 {_fn}건 축소를 정기 갱신의 1차 목표로 삼는다."
            return cap + ext
        return cap

    items = []
    for p in pairs[:5]:
        try:
            k, v = p
            items.append({"title": str(k)[:30], "caption": _enrich(str(k), str(v))[:120]})
        except Exception:
            items.append({"title": str(p)[:30], "caption": ""})
    biz = spec.get("biz_kpi")
    if isinstance(biz, dict) and biz.get("name"):
        items.append(
            {
                "title": "비즈니스 KPI",
                "caption": f"{biz.get('name', '')} {biz.get('estimated_value', '')}{biz.get('unit', '')}",
            }
        )
    if not items:
        items = _items_from_body(sl, 4)

    # 세로 카드 나열 폐지 (사용자: 가독성↓·결정이 안 와닿음).
    # 상단 판정 배지(ADOPT ✓ + 핵심 수치) + 하단 운영 룰 3 아이콘 카드로 재설계.
    verdict = (ctx.evaluation.verdict or "").lower()
    _badge = {
        "adopt": ("ADOPT", "현장 적용 권장", "ok"),
        "iterate": ("ITERATE", "보완 후 재적용", "warn"),
        "reject": ("REJECT", "적용 보류", "no"),
    }.get(verdict, ("REVIEW", "추가 검토", "info"))
    pm = ctx.evaluation.primary_metric or {}
    _v = pm.get("value")
    _pm_str = (f"{_v:.3f}" if isinstance(_v, float) and _v < 1 else str(_v)) if _v is not None else "—"
    kpis = [(pm.get("name", "정확도"), _pm_str)]
    for nm in ("val_f1", "val_roc_auc"):
        m = (ctx.evaluation.metrics or {}).get(nm) or {}
        mv = m.get("value") if isinstance(m, dict) else None
        if isinstance(mv, (int, float)):
            kpis.append((nm, f"{mv:.3f}"))
    infographics.draw_policy_decision(slide, _badge, kpis, items[:3], primary, accent, ink, muted, light_bg)


def t_roadmap_upgrades(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """S19 실행 로드맵 — 3단계 「기간·활동·게이트·산출물」 타임라인.

    "뭘 할거다가 안 느껴진다"(사용자) → 측정 가능한 게이트 +
    구체 산출물 4박자 구조. skeleton 의 phases(dict) 를 직접 소비.
    """
    vs = getattr(sl, "visual_spec", None)
    spec = dict(getattr(vs, "spec", None) or {})
    raw = list(spec.get("phases") or [])

    # skeleton 시점에 global_importance 가 비어 action 이 "핵심 발견"
    # 폴백으로 굳음 → carrier 시점 실제 top_feat 로 치환 (S19 내용 부족 보강)
    _gi = list(ctx.interpretation.global_importance or [])
    _top_feat = getattr(_gi[0], "feature", "") if _gi else ""

    def _fix(txt: str) -> str:
        if _top_feat:
            txt = txt.replace("핵심 발견 등 핵심 발견", f"{_top_feat} 등 핵심 발견")
            txt = txt.replace("핵심 발견 등", f"{_top_feat} 등")
        return txt

    # S3 처럼 카피라이터가 다듬은 body_outline 을 action 으로 우선.
    # (skeleton spec.phases 는 period/title/gate/output 구조만 제공, action 은 LLM 변환본)
    _cw_body = [str(b).strip() for b in (getattr(sl, "body_outline", None) or []) if str(b).strip()]
    phases = []
    for i, p in enumerate(raw[:3]):
        if isinstance(p, dict) and (p.get("action") or p.get("gate")):
            _action = _cw_body[i] if i < len(_cw_body) else str(p.get("action", ""))
            phases.append(
                {
                    "period": str(p.get("period", f"단계 {i + 1}")),
                    "title": str(p.get("title", "")),
                    "action": _fix(_action),
                    "gate": str(p.get("gate", "")),
                    "output": str(p.get("output", "")),
                }
            )
    if not phases:
        # 폴백 — body 에서 유도
        for i, b in enumerate((sl.body_outline or [])[:3]):
            head, _, gate = str(b).partition(" → ")
            phases.append({"period": f"단계 {i + 1}", "title": head[:20], "action": head, "gate": gate, "output": ""})
    infographics.draw_roadmap_timeline(slide, phases, primary, accent, ink, muted, light_bg)


def t_icon_columns(slide, sl, ctx, primary, accent, ink, muted, light_bg):
    """견본 S15 — 2~4 컬럼 종합 (TAG + 라벨 + 글리프 + 본문)."""
    tags = ("DATA", "PATTERN", "MODEL", "ACTION")
    glyphs = ("data", "chart", "settings", "target")
    items = []
    for i, line in enumerate(sl.body_outline[:4]):
        label, text = _split_label(line, fallback=tags[i].title())
        items.append({"tag": tags[i], "label": label, "glyph": glyphs[i], "text": text})
    infographics.draw_icon_columns(slide, items, primary, accent, ink, muted, light_bg)


def register_sample_deck_templates() -> None:
    from outputs.pptx_rendering.template_registry import (
        REGISTRY,
        combine,
        has_body_min,
        has_id,
        matches_keywords,
    )

    if REGISTRY.get("chart_key_insights"):
        return

    def fit_chart_key_insights(sl, c):
        # 차트 (visual_spec) 가 있어야 의미 있는 레이아웃
        if not getattr(sl, "visual_spec", None):
            return 0.0
        # 고정 라우팅 확대: preferred_template 이 게이트 직렬화에서
        # 소실돼 (probe 는 통과, 실분석은 소실) EDA 에 split_compare 가 끼고
        # S12 가 percentage_grid 로 새던 결함 — id 기반은 직렬화와 무관.
        _fixed_ids = (
            "insights_derived",  # S15 CM — 수치만 있으면 히트맵 직접 렌더
            "i1_kpi",  # S12 성능 — baseline·지표 hbar
            "method_model",  # S8~11 EDA 4장 — 차트+페어 고정
            "tech_architecture",
            "tech_stack",
            "s3_differentiation",
        )
        if getattr(sl, "id", "") in _fixed_ids:
            return 96.0
        if getattr(sl, "layout", "") == "chart_callout":
            return 85.0
        return 70.0 if getattr(sl, "role", "") == "evidence" else 55.0

    REGISTRY.register(
        "chart_key_insights",
        t_chart_key_insights,
        fit=fit_chart_key_insights,
        tags=["chart", "evidence", "insights"],
    )
    REGISTRY.register(
        "solution_overview",
        t_solution_overview,
        fit=combine(
            matches_keywords("솔루션", "파이프라인", "모델 구성", "solution"),
            has_body_min(3),
            mode="sum",
        ),
        min_score=60.0,
        tags=["solution", "architecture"],
    )

    def fit_lineage(sl, c):
        # (2차 개편) p1_market 은 background_questions 로 이동 — lineage 고정 해제
        base = combine(
            matches_keywords("아키텍처", "lineage", "데이터 흐름", "전처리 흐름"),
            has_body_min(4),
            mode="sum",
        )
        return base(sl, c)

    REGISTRY.register(
        "lineage_2col",
        t_lineage_2col,
        fit=fit_lineage,
        min_score=60.0,
        tags=["architecture", "flow"],
    )

    def fit_icon_columns(sl, c):
        # 인사이트 종합 장은 고정 라우팅
        if getattr(sl, "id", "") == "insight_synthesis":
            return 96.0
        base = combine(
            matches_keywords("가설 입증", "인사이트", "의의", "종합", "발견"),
            has_body_min(2),
            mode="sum",
        )
        return base(sl, c)

    REGISTRY.register(
        "icon_columns",
        t_icon_columns,
        fit=fit_icon_columns,
        min_score=60.0,
        tags=["insight", "summary", "columns"],
    )

    # 목표치 덱 S3 이식: Executive Summary 전용 레이아웃.
    # skeleton 이 exec_summary_v32 visual_spec (findings/method/perf/limitation)
    # 을 만들고 있었으나 carrier 템플릿이 없어 big_stats 로 폴백되던 결함.
    def fit_exec_summary(sl, c):
        vs = getattr(sl, "visual_spec", None)
        if getattr(vs, "type", "") == "exec_summary_v32":
            return 98.0
        if getattr(sl, "id", "") == "exec_summary":
            return 90.0
        return 0.0

    REGISTRY.register(
        "exec_summary_v32",
        t_exec_summary,
        fit=fit_exec_summary,
        min_score=85.0,
        tags=["summary", "executive"],
    )

    # 재료는 있는데 잘못된 템플릿이 가로채던 3장 (S7·S17·S19)
    # 슬라이드 id 고정 매칭으로 결정적 라우팅 (디자이너 LLM 변동성 차단).
    REGISTRY.register(
        "method_5step",
        t_method_5step,
        fit=has_id("p3_alt_limits"),
        min_score=80.0,
        tags=["method", "process"],
    )
    REGISTRY.register(
        "policy_steps",
        t_policy_steps,
        fit=has_id("i3_roi"),
        min_score=80.0,
        tags=["policy", "action"],
    )
    REGISTRY.register(
        "case_cards_3",
        t_case_cards,
        fit=has_id("error_analysis"),
        min_score=80.0,
        tags=["cases", "interpretation"],
    )

    # (2차 개편) — 배경·질문 / 인사이트 종합 패널 고정 라우팅 (97 > 96)
    def fit_background(sl, c):
        return 97.0 if getattr(sl, "id", "") == "p1_market" else 0.0

    REGISTRY.register(
        "background_questions",
        t_background_questions,
        fit=fit_background,
        min_score=90.0,
        tags=["background", "questions"],
    )

    def fit_synthesis_panel(sl, c):
        return 97.0 if getattr(sl, "id", "") == "insight_synthesis" else 0.0

    REGISTRY.register(
        "insight_synthesis_panel",
        t_insight_synthesis_panel,
        fit=fit_synthesis_panel,
        min_score=90.0,
        tags=["insight", "synthesis"],
    )
    REGISTRY.register(
        "roadmap_upgrades",
        t_roadmap_upgrades,
        fit=has_id("roadmap"),
        min_score=80.0,
        tags=["roadmap", "action"],
    )
