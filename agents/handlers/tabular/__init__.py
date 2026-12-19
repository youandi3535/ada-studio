"""agents.handlers.tabular — 정형 머신러닝(tabular_ml) 핸들러."""

from agents.handlers._base import register_module_capabilities
from agents.handlers.tabular import (
    eda,
    evaluator,
    insight,
    output_extras,
    preprocessor,
    profiler,
    proposer,
    selector,
)

for _cat in ("tabular_ml",):
    for _mod in (profiler, preprocessor, eda, selector, evaluator, insight, output_extras, proposer):
        register_module_capabilities(_cat, _mod)
