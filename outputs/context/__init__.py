"""outputs.context — 보고서 ReportContext (13묶음) + Citation·Completeness 게이트.

ReportArchitect·PPT 렌더러가 공유하는 데이터 진실원.

모듈 구조:
    schema.py            — 13묶음 dataclass + 직렬화/역직렬화
    builder.py           — PipelineState → ReportContext 정규화
    citation_manager.py  — ref_id 발급·색인·검증
    completeness.py      — 필수 묶음 검증·차단/경고 분기

Public re-exports (편의용 — 외부 호출자는 schema 직접 import 권장).
"""

from outputs.context.schema import (  # noqa: F401
    REPORT_CONTEXT_VERSION,
    AudienceInference,
    BaselineSet,
    BusinessKPI,
    Citation,
    CitationIndex,
    CodeArtifacts,
    CodeFile,
    DatasetProfile,
    DomainContext,
    EDAChart,
    EDAFindings,
    Evaluation,
    FeatureEngineering,
    FeatureSpec,
    GlobalImportance,
    Interpretation,
    LimitationItem,
    Limitations,
    Meta,
    ModelCandidate,
    ModelSelection,
    NotebookCell,
    PreprocessingStep,
    PreprocessingTrace,
    ReportContext,
    Training,
    TrainingRun,
)
