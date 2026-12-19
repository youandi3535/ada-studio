"""파이프라인 에이전트 클래스 23개의 목록 — 그래프 노드가 쓰는 22개와 SecurityGuardAgent.

orchestrator/graph.py 가 여기서 클래스를 import 한다. 클래스는 저마다의 파일에 있고,
이 파일은 모아서 세고(ALL_AGENT_CLASSES) 이름으로 찾게(AGENT_NAME_TO_CLASS) 할 뿐이다.
"""

from __future__ import annotations

# A 데이터 진단 (1)
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.eda_agent import EDAAgent

# E 평가·해석 (3)
from agents.eval_agent import EvalAgent
from agents.explainability import ExplainabilityAgent
from agents.feature_engineer import FeatureEngineerAgent
from agents.fine_tune_executor import FineTuneExecutorAgent

# B 의사결정 5게이트
from agents.gates.analysis_proposer import AnalysisProposerAgent
from agents.gates.methodology_proposer import MethodologyProposerAgent
from agents.gates.model_comparison_reporter import ModelComparisonReporterAgent
from agents.gates.model_strategy_proposer import ModelStrategyProposerAgent
from agents.gates.output_type_selector import OutputTypeSelectorAgent
from agents.hyperparameter_tuner import HyperparameterTunerAgent
from agents.insight import InsightAgent
from agents.metrics_aggregator import MetricsAggregatorAgent

# D 모델링 (5) + fine_tune_executor
from agents.model_selection import ModelSelectionAgent
from agents.preprocessing_choice import PreprocessingChoiceAgent

# C 전처리·EDA + 미니 게이트 (4)
from agents.preprocessing_strategist import PreprocessingStrategistAgent

# F 산출물 오케스트레이터 (2) — ReportArchitectAgent 추가
from agents.report_architect import ReportArchitectAgent
from agents.report_composer import ReportComposerAgent
from agents.security_guard import SecurityGuardAgent

# G 메타 (2)
from agents.self_learning import SelfLearningAgent
from agents.training_executor import TrainingExecutorAgent
from agents.training_monitor import TrainingMonitorAgent

# ---- 23 카운트 자가 검증 ----------------------------------------------------
ALL_AGENT_CLASSES = [
    DataDiagnosisAgent,
    AnalysisProposerAgent,
    MethodologyProposerAgent,
    ModelStrategyProposerAgent,
    ModelComparisonReporterAgent,
    OutputTypeSelectorAgent,
    PreprocessingStrategistAgent,
    FeatureEngineerAgent,
    EDAAgent,
    PreprocessingChoiceAgent,
    ModelSelectionAgent,
    HyperparameterTunerAgent,
    TrainingExecutorAgent,
    TrainingMonitorAgent,
    MetricsAggregatorAgent,
    FineTuneExecutorAgent,
    EvalAgent,
    ExplainabilityAgent,
    InsightAgent,
    ReportArchitectAgent,
    ReportComposerAgent,
    SelfLearningAgent,
    SecurityGuardAgent,
]
assert len(ALL_AGENT_CLASSES) == 23, f"expected 23 agents, got {len(ALL_AGENT_CLASSES)}"

AGENT_NAME_TO_CLASS = {cls.__name__: cls for cls in ALL_AGENT_CLASSES}
assert len(AGENT_NAME_TO_CLASS) == 23, "agent class names must be unique"

__all__ = [
    "ALL_AGENT_CLASSES",
    "AGENT_NAME_TO_CLASS",
    *(cls.__name__ for cls in ALL_AGENT_CLASSES),
]
