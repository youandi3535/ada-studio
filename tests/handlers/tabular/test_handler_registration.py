"""tabular 핸들러 스모크 — tabular_ml 등록 확인."""

from __future__ import annotations


def test_handlers_registered_ml():
    import agents.handlers.tabular  # noqa: F401
    from agents.handlers import HANDLER_REGISTRY

    for cat in ("tabular_ml",):
        reg = HANDLER_REGISTRY[cat]
        for cap in ("profile", "plan", "apply", "charts", "score", "evaluate"):
            assert cap in reg, f"missing {cap} for {cat}"


def test_profiler_imbalance(tab_state, tab_df):
    from pipelines.tabular_ml.diagnosis.measure_data_signals import profile

    extra = profile(tab_df, tab_state)
    assert "class_imbalance_ratio" in extra
    assert "cardinality_levels" in extra
