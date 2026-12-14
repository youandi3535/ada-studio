"""outputs.carriers.template_registry - Extensible template selection engine.

Adding a new template:
    @register("my_template", fit=my_fit_fn)
    def draw_my_template(slide, sl, ctx, primary, accent, ink, muted, light_bg):
        ...

The fit function returns a score 0..100 indicating how well this template
suits the slide+context. The engine picks the highest scoring template.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# Type aliases
FitFn = Callable[["Any", "Any"], float]  # (slide, ctx) -> score 0..100
DrawFn = Callable[..., None]  # signature varies by template


@dataclass
class TemplateSpec:
    name: str
    draw: DrawFn
    fit: FitFn
    tags: list[str] = field(default_factory=list)
    min_score: float = 10.0  # below this score, template won't be chosen


class TemplateRegistry:
    """Global registry of available slide templates."""

    def __init__(self) -> None:
        self._specs: dict[str, TemplateSpec] = {}

    def register(
        self, name: str, draw: DrawFn, fit: FitFn, tags: Optional[list[str]] = None, min_score: float = 10.0
    ) -> None:
        self._specs[name] = TemplateSpec(
            name=name,
            draw=draw,
            fit=fit,
            tags=list(tags or []),
            min_score=min_score,
        )

    def all(self) -> list[TemplateSpec]:
        return list(self._specs.values())

    def get(self, name: str) -> Optional[TemplateSpec]:
        return self._specs.get(name)

    def best_for(self, slide, ctx) -> Optional[TemplateSpec]:
        """Pick the highest scoring template for a given slide+context.

        Honors slide.meta override if present (slide.preferred_template).
        """
        # Manual override via slide attribute
        override = getattr(slide, "preferred_template", None)
        if override and override in self._specs:
            return self._specs[override]
        # Score all templates
        best: Optional[TemplateSpec] = None
        best_score = -1.0
        for spec in self._specs.values():
            try:
                score = float(spec.fit(slide, ctx))
            except Exception:
                continue
            if score < spec.min_score:
                continue
            if score > best_score:
                best = spec
                best_score = score
        return best

    def candidates_for(
        self,
        slide,
        ctx,
        top_n: int = 7,
        min_score: Optional[float] = None,
    ) -> list[TemplateSpec]:
        """LLM 디자인 선택을 위한 *적합 후보 N개* 반환.

        ``best_for`` 는 점수 매겨 1개만 반환 — 단조로움.
        ``candidates_for`` 는 *상위 N개* 를 반환해 LLM 이 데이터·분석방향 보고
        그 중 1개를 *판단* 으로 선택하도록.

        선정 기준:
            1. 각 spec 의 ``min_score`` 필터 (기본) — 완전 부적합한 건 제외
            2. (옵션) 추가 ``min_score`` 인자로 더 엄격하게 컷
            3. 점수 내림차순으로 상위 ``top_n`` 개만 반환
            4. ``slide.preferred_template`` 오버라이드 있으면 *최상위로 강제 포함*

        반환:
            ``TemplateSpec`` 리스트 — LLM 프롬프트에 *이름 + tags + 점수* 형태로 전달 가능

        Examples:
            >>> candidates = REGISTRY.candidates_for(slide, ctx, top_n=5)
            >>> for spec in candidates:
            ...     print(spec.name, spec.tags)
        """
        # Manual override — 1순위로 보장 (LLM 도 보고 인지)
        override = getattr(slide, "preferred_template", None)
        forced: Optional[TemplateSpec] = None
        if override and override in self._specs:
            forced = self._specs[override]

        # 모든 spec 점수 계산 + 자체 min_score + 추가 min_score 필터
        scored: list[tuple[float, TemplateSpec]] = []
        for spec in self._specs.values():
            try:
                score = float(spec.fit(slide, ctx))
            except Exception:
                continue
            if score < spec.min_score:
                continue
            if min_score is not None and score < min_score:
                continue
            scored.append((score, spec))

        # 점수 내림차순 정렬 후 상위 N개
        scored.sort(key=lambda t: -t[0])
        top = [spec for _, spec in scored[:top_n]]

        # 강제 포함 항목이 Top N 에 없으면 맨 앞에 추가
        if forced is not None and forced not in top:
            top.insert(0, forced)
            top = top[:top_n]

        return top


# Global default registry
REGISTRY = TemplateRegistry()


def register(
    name: str, *, fit: FitFn, tags: Optional[list[str]] = None, min_score: float = 10.0
) -> Callable[[DrawFn], DrawFn]:
    """Decorator to register a draw function as a template."""

    def deco(draw: DrawFn) -> DrawFn:
        REGISTRY.register(name, draw, fit, tags, min_score)
        return draw

    return deco


# ==============================================================
# Common fit predicates - reusable building blocks
# ==============================================================


def has_metrics(min_n: int = 1) -> FitFn:
    return lambda sl, c: 60.0 if len(c.evaluation.metrics) >= min_n else 0.0


def has_id(*ids: str) -> FitFn:
    s = set(ids)
    return lambda sl, c: 90.0 if sl.id in s else 0.0


def has_layout(*layouts: str) -> FitFn:
    s = set(layouts)
    return lambda sl, c: 70.0 if sl.layout in s else 0.0


def has_role(*roles: str) -> FitFn:
    s = set(roles)
    return lambda sl, c: 55.0 if sl.role in s else 0.0


def has_body_min(n: int) -> FitFn:
    return lambda sl, c: 50.0 if len(sl.body_outline) >= n else 0.0


def matches_keywords(*kws: str) -> FitFn:
    s = [k.lower() for k in kws]

    def f(sl, c):
        text = (sl.id + " " + (sl.title_ko or "") + " " + (sl.so_what or "")).lower()
        return 40.0 if any(k in text for k in s) else 0.0

    return f


def combine(*fns: FitFn, mode: str = "max") -> FitFn:
    """Combine multiple fit functions: max, sum, or mul."""

    def f(sl, c):
        vals = [fn(sl, c) for fn in fns]
        if mode == "sum":
            return sum(vals)
        if mode == "mul":
            r = 1.0
            for v in vals:
                r *= v / 100.0
            return r * 100.0
        return max(vals) if vals else 0.0

    return f
