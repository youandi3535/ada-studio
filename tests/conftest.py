"""pytest 공통 fixture."""

from __future__ import annotations

import os
import tempfile

import pytest

from tests.fail_skipped_tests import pytest_make_collect_report, pytest_runtest_makereport  # noqa: F401

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")
# 파일 저장소는 항상 테스트 전용 임시 폴더로 강제한다(setdefault 아님) —
#   컨테이너 안(하네스 샌드박스 포함)에서 돌려도 실제 저장소·백업에 테스트 파일이 섞이지 않게.
os.environ["ADA_STORE_DIR"] = tempfile.mkdtemp(prefix="ada-test-store-")


@pytest.fixture
def titanic_df():
    import pandas as pd

    return pd.DataFrame(
        {
            "Pclass": [1, 2, 3, 1, 3, 2, 1, 3, 2, 3] * 12,
            "Age": [22, 35, 26, 54, 2, 27, 14, 4, 58, 20] * 12,
            "Fare": [7.25, 71.83, 7.92, 51.86, 21.07, 11.13, 30.07, 16.7, 26.55, 8.05] * 12,
            "Sex_male": [1, 0, 0, 0, 1, 1, 1, 0, 0, 1] * 12,
            "Survived": [0, 1, 1, 1, 0, 0, 0, 1, 1, 0] * 12,
        }
    )


@pytest.fixture
def pipeline_state_min():
    from ada.core.state import PipelineState

    return PipelineState(
        job_id="00000000-0000-0000-0000-000000000001",
        file_id="uploads/test/iris.csv",
        category="tabular_ml",
        target_column="Survived",
        user_intent="고객 생존 예측",
    )


@pytest.fixture(autouse=True)
def _no_saved_ai_answers(monkeypatch):
    """시험끼리 AI 의 답을 나눠 쓰지 않는다. 저장을 확인하는 시험만 스스로 켠다."""
    import tools.saved_ai_answers as saved

    def off():
        raise ConnectionError("no saved answers in tests")

    monkeypatch.setattr(saved, "get_redis", off)
