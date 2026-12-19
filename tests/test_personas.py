"""페르소나 23종 자가 검증."""

from __future__ import annotations


def test_personas_count():
    from agents.personas import PERSONAS

    assert len(PERSONAS) == 23


def test_personas_prefix():
    from agents.personas import PERSONAS

    for name, p in PERSONAS.items():
        assert p.startswith("당신은"), f"{name}: must start with 당신은"
