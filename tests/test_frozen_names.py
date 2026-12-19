"""바꾸면 조용히 고장 나는 이름 고정 — 문자열로 이어져 있어 import 오류가 나지 않는 것들.

바꿔야 한다면 이 시험과 함께, docs/CONVENTIONS.md "바꾸지 않는 이름" 절에 적힌 쓰는 곳을 모두 고친다.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

GRAPH_NODES = {
    "data_diagnosis",
    "gate_direction",
    "eda_agent",
    "gate_methodology",
    "preprocessing_strategist",
    "feature_engineer",
    "preprocessing_choice",
    "gate_model_strategy",
    "model_selection",
    "hyperparameter_tuner",
    "training_executor",
    "training_monitor",
    "metrics_aggregator",
    "gate_best_model",
    "fine_tune_executor",
    "eval_agent",
    "explainability",
    "insight",
    "report_architect",
    "gate_outputs",
    "report_composer",
    "self_learning_dispatch",
}
CELERY_TASKS = {
    "ada.pipeline.run",
    "ada.pipeline.resume",
    "ada.g2.eda_prefetch",
    "ada.g3.pre_prefetch",
    "ada.meta.ping",
    "ada.guardian.decay",
    "ada.guardian.retract",
    "ada.guardian.stalled_jobs_scan",
    "ada.backup.run",
    "ada.backup.if_due",
}
TABULAR_CAPABILITIES = {
    "profile", "plan", "apply", "apply_split", "charts", "score", "evaluate", "assets", "g1", "g2",
}  # fmt: skip
NY_FOLDERS = ("agents/handlers/tabular", "pipelines/tabular_ml", "tests/handlers/tabular")


def test_graph_nodes():
    """노드 이름은 화면 진행 표시·재개·실행 기록이 문자열로 쓴다."""
    pytest.importorskip("langgraph")
    from orchestrator.graph import build_graph

    assert set(build_graph().get_graph().nodes) - {"__start__", "__end__"} == GRAPH_NODES


def test_agent_class_names_match_db_and_personas():
    """클래스 이름은 페르소나(PERSONAS)와 DB 메타데이터(AGENT_META)의 키다."""
    from ada.db.seeds import AGENT_META
    from agents.personas import PERSONAS
    from agents.pipeline_node_registry import AGENT_NAME_TO_CLASS

    assert {row[0] for row in AGENT_META} == set(PERSONAS) == set(AGENT_NAME_TO_CLASS)


def test_celery_task_names():
    """api 와 워커는 작업을 이름 문자열로 주고받는다."""
    pytest.importorskip("celery")
    import orchestrator.backup_tasks  # noqa: F401
    import orchestrator.guardian_tasks  # noqa: F401
    from orchestrator.runner import celery_app

    assert {name for name in celery_app.tasks if name.startswith("ada.")} == CELERY_TASKS


def test_tabular_handler_capabilities():
    """핸들러는 함수 이름으로 자동 등록되고 get_handler(분류, 이름)으로 찾는다."""
    import agents.handlers.tabular  # noqa: F401
    from agents.handlers import HANDLER_REGISTRY

    assert TABULAR_CAPABILITIES <= set(HANDLER_REGISTRY["tabular_ml"])


def test_module_paths_kept_as_strings_exist():
    """모듈 경로를 문자열로 들고 있다가 나중에 import 하는 곳."""
    from agents.hyperparameter_tuner import _SEARCH_SPACE_MODULES
    from agents.insight import CATEGORY_TO_MODULE

    for path in [*_SEARCH_SPACE_MODULES.values(), *CATEGORY_TO_MODULE.values()]:
        assert importlib.util.find_spec(path), path


def _is_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:  # 앞부분이 폴더가 아니라 파일일 때
        return False


def test_names_used_by_tabular_owner_exist():
    """정형 ML 영역(NY)이 공용 코드에서 import 하는 이름. 함수 안 import 라 깨져도 예외 처리에 묻힌다."""
    missing = []
    for folder in NY_FOLDERS:
        for path in sorted((ROOT / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                    continue
                if node.module.split(".")[0] not in ("ada", "agents", "orchestrator", "outputs", "pipelines", "tools"):
                    continue
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if not hasattr(module, alias.name) and not _is_module(f"{node.module}.{alias.name}"):
                        missing.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.module}.{alias.name}")
    assert not missing
