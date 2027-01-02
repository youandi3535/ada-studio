"""동작 고정(characterization) 시험 — 정리·리팩터링 전후로 결과가 같아야 한다.

LLM 호출은 ``BaseAgent._call_llm`` 하나로만 나가므로(R-004) 그 자리를 실패 스텁으로 바꿔
LLM 이 없을 때의 결정적 경로를 고정한다. 의도한 변경이면 스냅샷을 다시 만든다:

    ADA_UPDATE_SNAPSHOT=1 pytest tests/integration/test_characterization.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

_SNAPSHOT = Path(__file__).parent / "snapshots" / "characterization.json"


async def _llm_unavailable(self, *args, **kwargs):
    raise RuntimeError("LLM 스텁: 시험에서는 LLM 을 부르지 않는다")


def _draw_plain_icon(folder: Path):
    """아이콘 그림을 대신 그린다 — 그림 변환 도구나 만들어 둔 그림이 없는 컴퓨터에서도 결과가 같게."""
    from PIL import Image

    from tools.visual.svg_tool import svg_icon_path

    def draw(icon_name: str, color: str = "", size_px: int = 8) -> Path | None:
        if svg_icon_path(icon_name) is None:
            return None
        path = folder / f"{icon_name}.png"
        Image.new("RGB", (8, 8)).save(path)
        return path

    return draw


def _graph_signature() -> dict:
    from orchestrator.graph import build_graph

    graph = build_graph().get_graph()
    return {
        "nodes": sorted(str(n) for n in graph.nodes),
        "edges": sorted(f"{e.source}->{e.target}" for e in graph.edges),
    }


def _celery_signature() -> dict:
    from orchestrator.runner import celery_app

    return {
        "include": sorted(celery_app.conf.include),
        "routes": sorted(celery_app.conf.task_routes),
        "beat": sorted(celery_app.conf.beat_schedule),
    }


def _deck_signature(tmp_path: Path) -> dict:
    from pptx import Presentation

    from outputs.architect.plan import ReportPlan
    from outputs.architect.skeletons import ml_pitch
    from outputs.pptx_rendering.pptx_designer import generate_pptx_designed
    from tests.integration._skeleton_ctx_factory import make_rich_ctx

    decks = {}
    for verdict in ("adopt", "reject"):
        ctx = make_rich_ctx("tabular_ml", verdict=verdict)
        path = tmp_path / f"{verdict}.pptx"
        # 실제 파이프라인처럼 계획을 dict 로 저장했다가 되살린 뒤 그린다(복원 경로까지 고정).
        plan = ReportPlan.from_dict(ml_pitch.build(ctx, {}).to_dict())
        generate_pptx_designed(plan, ctx, path)
        slides = []
        for slide in Presentation(str(path)).slides:
            kinds: dict[str, int] = {}
            for shape in slide.shapes:
                kinds[str(shape.shape_type)] = kinds.get(str(shape.shape_type), 0) + 1
            slides.append(dict(sorted(kinds.items())))
        decks[verdict] = slides
    return decks


@pytest.mark.integration
def test_characterization(monkeypatch, tmp_path):
    pytest.importorskip("langgraph")
    pytest.importorskip("pptx")
    from agents.base import BaseAgent

    monkeypatch.setattr(BaseAgent, "_call_llm", _llm_unavailable)
    monkeypatch.setattr("outputs.pptx_rendering.pptx_designer.svg_to_png_recolored", _draw_plain_icon(tmp_path))
    actual = {
        "graph": _graph_signature(),
        "celery": _celery_signature(),
        "deck": _deck_signature(tmp_path),
    }
    if os.environ.get("ADA_UPDATE_SNAPSHOT") == "1":
        _SNAPSHOT.write_text(json.dumps(actual, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    expected = json.loads(_SNAPSHOT.read_text())
    assert actual["graph"] == expected["graph"]
    assert actual["celery"] == expected["celery"]
    assert actual["deck"] == expected["deck"]
