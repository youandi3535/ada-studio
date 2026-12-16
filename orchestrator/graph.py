"""orchestrator.graph — LangGraph v2 (25 노드). 노드 오류는 END 로 가고 runner 가 failed 로 끝낸다.

Day04 v2 §1~§4 + ADR-006 Phase 1.
PostgresSaver checkpointer 로 영속화.
report_architect 노드 추가 (insight → report_architect → gate_outputs).
"""

from __future__ import annotations

import os
import traceback
from collections.abc import Callable
from functools import wraps
from typing import Any

from ada.core.state import PipelineState
from agents.stubs import (
    AnalysisProposerAgent,
    DataProfilerAgent,
    EDAAgent,
    EvalAgent,
    ExplainabilityAgent,
    FeatureEngineerAgent,
    FineTuneExecutorAgent,
    HyperparameterTunerAgent,
    InsightAgent,
    IntentElicitorAgent,
    MethodologyProposerAgent,
    MetricsAggregatorAgent,
    ModelComparisonReporterAgent,
    ModelSelectionAgent,
    ModelStrategyProposerAgent,
    OutputTypeSelectorAgent,
    PreprocessingChoiceAgent,
    PreprocessingStrategistAgent,
    ReportArchitectAgent,
    ReportComposerAgent,
    SchemaValidatorAgent,
    SelfLearningAgent,
    SupervisorAgent,
    TrainingExecutorAgent,
    TrainingMonitorAgent,
)

try:
    from langgraph.graph import END, StateGraph
except Exception:  # pragma: no cover - langgraph 미설치 환경
    StateGraph = None  # type: ignore
    END = "END"  # type: ignore


# 게이트 노드: 동일 클래스를 그대로 사용 (BaseGate 가 interrupt 직전 상태 마킹)
GATE_NODES = {
    "gate_direction": AnalysisProposerAgent,
    "gate_methodology": MethodologyProposerAgent,
    "gate_model_strategy": ModelStrategyProposerAgent,
    "gate_best_model": ModelComparisonReporterAgent,
    "gate_outputs": OutputTypeSelectorAgent,
}

INTERRUPT_AFTER = list(GATE_NODES.keys())


# ---------------------------------------------------------------------------
# ADR-006 Phase 1 — safe_node 어댑터
# ---------------------------------------------------------------------------
def _coerce_to_pipeline_state(state) -> PipelineState:
    """LangGraph resume 시 dict/AddableValuesDict 로 복원된 state 를 PipelineState 로 변환.

    ainvoke(None) 으로 이어 실행하면 LangGraph 가 체크포인트 값을
    그대로 dict 로 넘길 수 있다. Pydantic 속성 접근(.job_id 등)이 깨지는 문제를 방지.
    """
    if isinstance(state, PipelineState):
        return state
    try:
        raw = dict(state) if hasattr(state, "items") else vars(state)
        return PipelineState.model_validate(raw)
    except Exception:
        return state  # type: ignore[return-value]


def _agent_session_cm(agent: Any):
    """세션 주입 대상이면 AsyncSessionLocal() CM 반환, 아니면 None.

    제어 스위치(2단):
      - 마스터 킬스위치 env ``ADA_AGENT_DB_SESSION=off`` → 전면 비활성(즉시 복귀, 워커 재시작).
      - ``agent.uses_db_session=True`` 노드만 세션을 받는다(data_profiler·self_learning 등 — additive).
      - ``agent.rag_reader=True``(KB 를 읽어 분석 결과를 바꾸는 노드)는 추가로 env ``ADA_RAG_ENRICH=on``
        일 때만 세션을 받는다(기본 off → 분석 동작 무변경, 사용자 A/B 검증 후 활성).
    """
    if os.environ.get("ADA_AGENT_DB_SESSION", "on").strip().lower() == "off":
        return None
    if not getattr(agent, "uses_db_session", False):
        return None
    if getattr(agent, "rag_reader", False) and os.environ.get("ADA_RAG_ENRICH", "off").strip().lower() not in (
        "on",
        "1",
        "true",
    ):
        return None
    try:
        from ada.db.session import AsyncSessionLocal

        return AsyncSessionLocal()
    except Exception:  # noqa: BLE001
        return None


def safe_node(agent_callable: Callable) -> Callable:
    """모든 일반 노드를 감싸는 어댑터.

    노드가 raise 한 예외에서 ``_ada_state`` 를 꺼내 state 로 반환 → 그래프는
    정상 transition 으로 진행하고, route_after_* 가 ``state.error`` 를 보면 END 로 보낸다
    (runner 종착점이 failed 표시 + 실패 기록).

    uses_db_session 노드에는 전용 DB 세션을 주입한다(성공 시 commit, 예외 시
    rollback, 항상 self.session 복원). 세션 컨텍스트 자체 실패(연결 등)는 무세션으로 폴백해
    분석이 끊기지 않게 한다. commit 실패도 best-effort(분석 성공 > DB 기록).
    """

    @wraps(agent_callable)
    async def wrapped(state):
        state = _coerce_to_pipeline_state(state)
        if getattr(state, "error", None):
            return state

        def _handle_exc(e):
            attached = getattr(e, "_ada_state", None)
            if attached is not None:
                return attached
            return state.with_update(
                error=f"{type(e).__name__}: {e}"[:2000],
                error_traceback=traceback.format_exc()[:8000],
            )

        session_cm = _agent_session_cm(agent_callable)
        if session_cm is None:
            try:
                return await agent_callable(state)
            except Exception as e:
                return _handle_exc(e)

        # 세션 주입 경로
        try:
            async with session_cm as session:
                agent_callable.session = session
                try:
                    result = await agent_callable(state)
                    try:
                        await session.commit()
                    except Exception:  # noqa: BLE001 — 커밋 실패는 분석을 깨지 않는다(기록만 유실)
                        try:
                            await session.rollback()
                        except Exception:  # noqa: BLE001
                            pass
                    return result
                except Exception as e:
                    try:
                        await session.rollback()
                    except Exception:  # noqa: BLE001
                        pass
                    return _handle_exc(e)
                finally:
                    agent_callable.session = None
        except Exception:
            # 세션 컨텍스트 자체 실패(연결 등) → 무세션으로 1회 실행해 분석을 이어간다.
            agent_callable.session = None
            try:
                return await agent_callable(state)
            except Exception as e2:
                return _handle_exc(e2)

    return wrapped


def safe_gate_node(agent_callable: Callable) -> Callable:
    """gate_outputs 전용 래퍼 — 상위 노드 에러가 있어도 반드시 실행.

    insight/explainability 실패로 state.error 가 세팅된 상태에서도
    G6 proposals 를 생성해 사용자에게 선택지를 제공한다.
    에러는 클리어 후 실행 (gate 자체 실패 시에는 다시 state.error 세팅).
    지우는 에러는 runner 종착점에 닿지 않으므로, 지우기 전에 failure_logs 에 남긴다.
    """

    @wraps(agent_callable)
    async def wrapped(state):
        state = _coerce_to_pipeline_state(state)
        if getattr(state, "error", None):
            from ada.failures.record import record_failure

            await record_failure(
                error_message=str(state.error),
                stack_trace=str(getattr(state, "error_traceback", "") or ""),
                job_id=str(getattr(state, "job_id", "") or "") or None,
                source="graph_gate",
            )
            state = state.with_update(error=None)
        try:
            return await agent_callable(state)
        except Exception as e:
            attached = getattr(e, "_ada_state", None)
            if attached is not None:
                return attached
            return state.with_update(
                error=f"{type(e).__name__}: {e}"[:2000],
                error_traceback=traceback.format_exc()[:8000],
            )

    return wrapped


def _add_agent_node(g: Any, node_name: str, agent: Any, wrapper: Callable | None = None) -> None:
    """에이전트를 그래프 노드로 등록하고, 노드 이름을 그 에이전트의 진행률 키로 정한다.

    진행률 구간표(runner.AGENT_PHASE_MAP)는 노드 이름이 키다. 예전에는 클래스 이름에서 키를
    추측해(EDAAgent → "e_d_a", AnalysisProposerAgent → "analysis_proposer") 9개 노드가
    진행률을 하나도 내지 않았다. 노드 이름 하나를 기준으로 삼아 어긋날 수 없게 한다.
    """
    agent.progress_key = node_name
    g.add_node(node_name, (wrapper or safe_node)(agent))


# ---------------------------------------------------------------------------
# 라우팅 함수 — 모두 state.error 가 있으면 "END" 로 보낸다
# ---------------------------------------------------------------------------
def _route_unless_error(next_node: str, name: str) -> Callable[[PipelineState], str]:
    """오류가 있으면 "END", 없으면 언제나 next_node 로 보내는 라우터를 만든다."""

    def route(state: PipelineState) -> str:
        return "END" if _coerce_to_pipeline_state(state).error else next_node

    route.__name__ = route.__qualname__ = name
    return route


def route_after_supervisor(state: PipelineState) -> str:
    state = _coerce_to_pipeline_state(state)
    if state.error:
        return "END"
    return state.next_agent or "intent_elicitor"


def route_after_validation(state: PipelineState) -> str:
    state = _coerce_to_pipeline_state(state)
    if state.error:
        return "END"
    # schema_validator 는 검증 실패 시에도 category 를 강제 변경하지 않고 warning 만 추가한 뒤
    # error=None + next_agent="gate_direction" 으로 진행시킨다(soft-fail). error 없이 END 로 가면
    # runner 가 잡을 completed 로 잘못 표시하므로, 오류가 없을 때의 기본값은 gate_direction 이다.
    return state.next_agent if state.next_agent == "gate_direction" else "gate_direction"


def route_after_feature_engineer(state: PipelineState) -> str:
    state = _coerce_to_pipeline_state(state)
    if state.error:
        return "END"
    if state.preprocessing_plan and any(s.get("needs_review") for s in state.preprocessing_plan):
        return "preprocessing_choice"
    return "gate_model_strategy"


route_after_metrics = _route_unless_error("gate_best_model", "route_after_metrics")


def route_after_gate_best_model(state: PipelineState) -> str:
    state = _coerce_to_pipeline_state(state)
    if state.error:
        return "END"
    g5 = state.gate_responses.get("G5", {})
    if g5.get("user_choice", {}).get("requires_finetune"):
        return "fine_tune_executor"
    return "eval_agent"


route_after_g4 = route_after_gate_best_model


def route_after_eval(state: PipelineState) -> str:
    state = _coerce_to_pipeline_state(state)
    if state.error:
        return "END"
    _RELOOP_TARGETS = {"hyperparameter_tuner", "feature_engineer", "preprocessing_strategist"}
    if state.next_agent in _RELOOP_TARGETS:
        return state.next_agent
    return "explainability"


route_after_g5 = _route_unless_error("report_composer", "route_after_g5")


route_after_report_composer = _route_unless_error("self_learning_dispatch", "route_after_report_composer")


route_after_self_learning = _route_unless_error("END", "route_after_self_learning")


# ---------------------------------------------------------------------------
# 그래프 빌더
# ---------------------------------------------------------------------------
def build_graph(checkpointer: Any | None = None) -> Any:
    if StateGraph is None:
        raise RuntimeError("langgraph 가 설치되지 않았습니다. pip install langgraph==0.3.34")

    g = StateGraph(PipelineState)

    _add_agent_node(g, "supervisor", SupervisorAgent())
    _add_agent_node(g, "intent_elicitor", IntentElicitorAgent())
    _add_agent_node(g, "data_profiler", DataProfilerAgent())
    _add_agent_node(g, "schema_validator", SchemaValidatorAgent())
    _add_agent_node(g, "gate_direction", GATE_NODES["gate_direction"]())
    _add_agent_node(g, "eda_agent", EDAAgent())
    _add_agent_node(g, "gate_methodology", GATE_NODES["gate_methodology"]())
    _add_agent_node(g, "preprocessing_strategist", PreprocessingStrategistAgent())
    _add_agent_node(g, "feature_engineer", FeatureEngineerAgent())
    _add_agent_node(g, "preprocessing_choice", PreprocessingChoiceAgent())
    _add_agent_node(g, "gate_model_strategy", GATE_NODES["gate_model_strategy"]())
    _add_agent_node(g, "model_selection", ModelSelectionAgent())
    _add_agent_node(g, "hyperparameter_tuner", HyperparameterTunerAgent(n_trials=5, timeout_per_model_sec=60))
    _add_agent_node(g, "training_executor", TrainingExecutorAgent())
    _add_agent_node(g, "training_monitor", TrainingMonitorAgent())
    _add_agent_node(g, "metrics_aggregator", MetricsAggregatorAgent())
    _add_agent_node(g, "gate_best_model", GATE_NODES["gate_best_model"]())
    _add_agent_node(g, "fine_tune_executor", FineTuneExecutorAgent())
    _add_agent_node(g, "eval_agent", EvalAgent())
    _add_agent_node(g, "explainability", ExplainabilityAgent())
    _add_agent_node(g, "insight", InsightAgent())
    # Phase 2 통합: ReportArchitect 가 state.report_plan 채움.
    # silent-safe (실패해도 state.error 안 세우고 gate_outputs 로 통과).
    _add_agent_node(g, "report_architect", ReportArchitectAgent())
    _add_agent_node(g, "gate_outputs", GATE_NODES["gate_outputs"](), wrapper=safe_gate_node)
    _add_agent_node(g, "report_composer", ReportComposerAgent())
    _add_agent_node(g, "self_learning_dispatch", SelfLearningAgent())

    g.set_entry_point("supervisor")

    # ---- 고정 엣지 -----------------------------------------------------
    g.add_edge("intent_elicitor", "data_profiler")
    g.add_edge("data_profiler", "schema_validator")
    g.add_edge("preprocessing_strategist", "feature_engineer")
    g.add_edge("preprocessing_choice", "gate_model_strategy")
    g.add_edge("gate_direction", "eda_agent")
    g.add_edge("eda_agent", "gate_methodology")
    g.add_edge("gate_methodology", "preprocessing_strategist")
    g.add_edge("gate_model_strategy", "model_selection")
    g.add_edge("model_selection", "hyperparameter_tuner")
    g.add_edge("hyperparameter_tuner", "training_executor")
    g.add_edge("training_executor", "training_monitor")
    g.add_edge("training_monitor", "metrics_aggregator")
    g.add_edge("fine_tune_executor", "eval_agent")
    g.add_edge("explainability", "insight")
    # insight → report_architect → gate_outputs 로 분기.
    # report_architect 는 silent-safe 로 state.error 안 세팅 → 단순 고정 엣지로 충분.
    g.add_edge("insight", "report_architect")
    g.add_edge("report_architect", "gate_outputs")

    # ---- 조건부 엣지 ---------------------------------------------------
    g.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "intent_elicitor": "intent_elicitor",
            "data_profiler": "data_profiler",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "schema_validator",
        route_after_validation,
        {
            "gate_direction": "gate_direction",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "feature_engineer",
        route_after_feature_engineer,
        {
            "preprocessing_choice": "preprocessing_choice",
            "gate_model_strategy": "gate_model_strategy",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "metrics_aggregator",
        route_after_metrics,
        {
            "gate_best_model": "gate_best_model",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "gate_best_model",
        route_after_g4,
        {
            "fine_tune_executor": "fine_tune_executor",
            "eval_agent": "eval_agent",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "eval_agent",
        route_after_eval,
        {
            "explainability": "explainability",
            "hyperparameter_tuner": "hyperparameter_tuner",
            "feature_engineer": "feature_engineer",
            "preprocessing_strategist": "preprocessing_strategist",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "gate_outputs",
        route_after_g5,
        {
            "report_composer": "report_composer",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "report_composer",
        route_after_report_composer,
        {
            "self_learning_dispatch": "self_learning_dispatch",
            "END": END,
        },
    )
    g.add_conditional_edges(
        "self_learning_dispatch",
        route_after_self_learning,
        {
            "END": END,
        },
    )

    # ---- 컴파일 (인터럽트 + 체크포인터) -------------------------------
    compile_kwargs: dict[str, Any] = {"interrupt_after": INTERRUPT_AFTER}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer
    return g.compile(**compile_kwargs)
