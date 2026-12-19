"""산출물 등록 자가 검증 — PPT(OUT-01) 1종."""

from __future__ import annotations


def test_generator_count():
    from outputs import GENERATORS

    assert set(GENERATORS.keys()) == {"OUT-01"}


def test_generator_codes():
    from outputs import GENERATORS

    for code, cls in GENERATORS.items():
        assert cls.output_code == code
