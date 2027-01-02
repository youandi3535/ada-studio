"""ada.core.lang_guard.has_non_korean_options — 게이트 제안 옵션의 한국어 검사."""

from __future__ import annotations

from ada.core.lang_guard import has_non_korean_options, strip_cjk_han


def test_all_korean_options_pass() -> None:
    options = [{"title": "피처 중요도 분석", "rationale": "어떤 변수가 생존에 영향을 주는지 본다"}]
    assert has_non_korean_options(options) is False


def test_han_character_in_rationale_is_flagged() -> None:
    options = [
        {"title": "피처 중요도 분석", "rationale": "정상 문장"},
        {"title": "모델 비교", "rationale": "모델 性能 비교"},
    ]
    assert has_non_korean_options(options) is True


def test_non_dict_items_and_other_keys_are_ignored() -> None:
    options = ["性能", {"title": "모델 비교", "models": ["性能"]}]
    assert has_non_korean_options(options) is False


def test_column_names_we_asked_about_are_not_stripped() -> None:
    """일본어 표에서는 열 이름이 한자다. 지우면 어느 열의 답인지 알 수 없다."""
    asked = "1) 納期遅れ 2) 出荷日"
    assert strip_cjk_han('{"納期遅れ": "늦었는지 여부, 性能"}', asked) == '{"納期遅れ": "늦었는지 여부, "}'
    assert strip_cjk_han("모델 性能 비교") == "모델  비교"
