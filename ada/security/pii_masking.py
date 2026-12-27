"""ada.security.pii_masking — 개인정보가 든 열 찾기와, AI·화면에 보이기 전 가리기 (LLM 없음).

개인정보를 AI 에게 물어 찾으면 묻는 순간 이미 나가므로, 열 이름과 값의 모양만으로 찾는다.
같은 값은 같은 가명(``<이름_3>``)으로 바꿔 '같은 사람이 반복된다'는 사실은 남긴다. 가명 → 원값 표는 만들지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from ada.security._pii_patterns import EMAIL_RE
from ada.security.redactor import redact

_NAME_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("이메일", re.compile(r"(?i)e-?mail|이메일|메일주소")),
    ("전화번호", re.compile(r"(?i)phone|mobile|(?:^|_)(?:tel|fax|hp)(?:$|_)|전화|휴대폰|핸드폰|연락처")),
    ("주민번호", re.compile(r"(?i)(?:^|_)ssn(?:$|_)|passport|주민(?:등록)?(?:번호|$)|외국인등록|여권")),
    (
        "이름",
        re.compile(
            r"(?i)^(?:(?:full|first|last|user|customer|patient|student|employee|member|person)[ _.]?)?name$"
            r"|^(?:이름|성명|성함|(?:고객|환자|회원|학생|직원|사원|담당자|작성자|신청자)(?:이름|명|성명))$"
        ),
    ),
    ("주소", re.compile(r"(?i)(?:^|_)(?:street|home)?_?address(?:$|_\d?)|주소")),
    ("생년월일", re.compile(r"(?i)birth|(?:^|_)dob(?:$|_)|생년|생일|출생일")),
    ("운전면허번호", re.compile(r"(?i)licen[cs]e[ _]?(?:no|num|number|id)|면허(?:증)?(?:번호|고유)")),
)
# 위 이름에 이 말이 뒤따르면 개인정보 자체가 아니라 그에 관한 구분·횟수다 ('주소지 유형', 'mobile_usage')
_ABOUT = re.compile(
    r"(?i)(?:유형|구분|종류|여부|등급|상태|방법|횟수|건수|통화량|사용량|시간|일자|지역"
    r"|type|status|usage|count|cnt|opened|flag|yn|minutes|time|date|rate|ratio|score|level|segment|category)$"
)
# 사람을 가리키는 말로 '끝나는' 열 이름 — 값까지 이름 모양일 때만 개인정보로 본다. '직원직급'·'customer_city' 는 아니다
_PERSON_HINT = re.compile(
    r"(?i)(?:고객|환자|회원|직원|사원|학생|교사|보호자|담당|담당의|가족|신청|작성|대표|계약|수령|예약|상담|의사|설계사"
    r"|판매원|기사|예금주|선수|강사|입금|승객)(?:자|인)?(?: ?(?:명|이름|성명))?$"
    r"|(?:이름|성명|성함)$"
    r"|(?:^|[_ .-])(?:customer|cust|client|member|patient|employee|emp|passenger|player"
    r"|student|teacher|user|guest|owner|contact|person"
    r"|parent|guardian"
    r"|manager|rep|agent|doctor|nurse|driver|seller|buyer|author|full|first|last|eng|english|korean|kor)"
    r"(?:[_ .-]?(?:full[_ .-]?)?(?:name|nm))?$|^(?:name|nm)$"
)
# 열 이름 끝에 덧붙은 것 — 'customer_name_kr', '담당자(정)', '고객명1'
_TAIL = re.compile(r"(?i)\s*\([^)]*\)$|[_ .-]?\d+$|[_ .-](?:kr|ko|kor|en|eng)$|(?<=[a-z]{3})s$")
# 한국 이름의 둘째·셋째 글자로 흔히 쓰이는 글자
_GIVEN = frozenset(
    "가건경광교국귀규균근금기길나남다단달담대덕도동두라란람래련례로록루류리린림만명모무문미민배백범별병보복봄봉비빈"
    "상새샘서석선설섭성세소솔송수숙순슬승시식신아안애양언연열영예오옥온완용우욱운웅원월유윤율은을의이인일임자재전정"
    "제조종주준중지진찬창채천철청초춘충치태택하학한해향헌혁현형혜호홍화환효후훈휘흠희"
)
_SURNAMES = (
    "김이박최정강조윤장임한오서신권황안송전홍유고문양손배백허남심노하곽성차주우구민류나진지엄채원천방공현함"
    "변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용"
)
_KOREAN_NAME = re.compile(rf"[{_SURNAMES}][가-힣]{{2}}\Z")
_ANY_KOREAN_NAME = re.compile(rf"(?:[{_SURNAMES}]|남궁|황보|제갈|선우|독고)[가-힣]{{1,2}}\Z")
_LATIN_NAME = re.compile(r"(?:[A-Z][a-z]+[ ,.]+){1,3}[A-Z][a-z]+\d*\Z|[A-Z][a-z]+ [A-Z]\.? ?[A-Z][a-z]+\Z")
_CAPITAL_NAME = re.compile(r"[A-Z]{2,}(?:[ ,-]+[A-Z]{2,}){1,3}\Z")
# 로마자로 적은 한국 성. 열 이름에 단서가 없어도 값의 절반 이상이 이 성으로 시작하거나 끝나면 사람 이름이다
_ROMAN_SURNAMES = frozenset(
    "kim lee yi park pak choi choe jung jeong chung cho kang yoon yun jang chang lim im han oh seo shin kwon hwang ahn"
    " song ryu yoo yu hong ko koh moon yang son bae baek heo hur nam shim noh ha kwak sung cha joo woo koo min".split()
)
_KOREAN_ADDRESS = re.compile(r"[가-힣]+(?:시|도|구|군)\s+\S*(?:구|군|읍|면|동|로|길)\b.*\d")
# 글 속에서 찾을 때 쓰는 모양. 앞뒤에 한글이 붙어도 찾도록 숫자만 경계로 본다
_PHONE = re.compile(
    r"(?<![\d.])(?:(?:\+?82[-. ]?|0)1[016789][-. ]?\d{3,4}[-. ]?\d{4}"
    r"|0(?:2|[3-6]\d|70)[-. )]\s?\d{3,4}[-. ]\d{4})(?!\d)"
)
_RRN = re.compile(r"(?<![\d.])(\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])-?\d{7}(?!\d)")
_CARD = re.compile(r"(?<![\d.])\d{4}([- ])\d{4}\1\d{4}\1\d{4}(?!\d)")
# 운전면허번호 '11-12-345678-90'(지역 2·연도 2·일련 6·검증 2)
_LICENSE = re.compile(r"(?<![\d-])\d{2}-\d{2}-\d{6}-\d{2}(?![\d-])")
_VALUE_RULES = (
    ("이메일", EMAIL_RE), ("주민번호", _RRN), ("전화번호", _PHONE), ("카드번호", _CARD), ("운전면허번호", _LICENSE),
)  # fmt: skip
# 생년월일다운 값 — 날이 든 날짜(1980-05-02, 19800502, 1980.5.2).
# 연도만(1980)은 나이로 쓰는 값이라 개인정보로 보지 않는다
_BIRTH_VALUE = re.compile(r"(?:19|20)\d{2}[-./]?(?:0?[1-9]|1[0-2])[-./]?(?:0?[1-9]|[12]\d|3[01])(?:\D.*)?\Z")
# 한 칸에 여러 사람을 이어 적을 때 쓰는 구분자
_MANY = re.compile(r"\s*[,;/|·]\s*")


def _is_rrn(value: str) -> bool:
    """주민·외국인등록번호로 있을 수 있는 13자리인지. 생년월일 뒤 숫자(성별·세기)가 출생 연도와 맞아야 한다.

    모양만 보면 주문번호·시각(202301010000, 1704067200000)도 주민번호처럼 보인다.
    """
    digits = value.replace("-", "")
    if not _RRN.fullmatch(value):
        return False
    recent = int(digits[:2]) <= date.today().year % 100
    return digits[6] in ("3478" if recent else "1256")


def _has_rrn(text: str) -> bool:
    """글 속에 주민번호가 있는지. 'ORD-2410…' 처럼 영문에 이어진 번호는 주문번호다."""
    return any(_is_rrn(m[0]) and not re.search(r"[A-Za-z]-?$", text[: m.start()]) for m in _RRN.finditer(text))


def _is_barcode(digits: str) -> bool:
    """상품 바코드(EAN-13)의 검증 숫자가 맞는지. '880…' 바코드는 주민번호와 모양이 같다."""
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(digits[:12]))
    return (10 - total % 10) % 10 == int(digits[12])


def _is_card(digits: str) -> bool:
    """카드번호 검증(룬 공식)."""
    doubled = [int(d) * (2 if i % 2 else 1) for i, d in enumerate(reversed(digits))]
    return sum(d - 9 if d > 9 else d for d in doubled) % 10 == 0


def _base_name(name: str) -> str:
    """열 이름에서 덧붙은 것을 떼고 낱말 경계를 맞춘다: 'CustomerFullName' → 'Customer_Full_Name'."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name.strip())
    while (shorter := _TAIL.sub("", name)) != name and shorter:
        name = shorter
    return name


def _are_korean_names(text: list[str]) -> bool:
    """열 이름에 단서가 없어도, 값 대부분이 '성 + 이름에 쓰는 두 글자'이면 사람 이름이다.

    '남성용·여성용'이나 '강원도·제주도'처럼 끝 글자가 같은 말은 이름이 아니다.
    """
    named = [v for v in text if _KOREAN_NAME.match(v) and v[1] in _GIVEN and v[2] in _GIVEN]
    return len(text) >= 4 and len(named) >= 0.7 * len(text) and len({v[2] for v in named}) >= 0.5 * min(len(named), 10)


def _are_roman_korean_names(text: list[str]) -> bool:
    """'LEE SOOJIN', 'John Kim'. 성이 두 가지 이상 나와야 한다 — 'New Moon·Full Moon' 은 이름이 아니다."""
    found = []
    for v in text:
        words = re.split(r"[ ,.-]+", v.lower())
        if 2 <= len(words) <= 4 and all(w.isascii() and w.isalpha() for w in words):
            found += [next((w for w in (words[0], words[-1]) if w in _ROMAN_SURNAMES), None)]
    surnames = [w for w in found if w]
    return len(text) >= 3 and len(surnames) >= 0.5 * len(text) and len(set(surnames)) >= 2


def _number_kind(text: list[str]) -> str | None:
    """구분 기호 없이 숫자로만 적힌 번호. 우연히 맞은 것이 아니도록 대부분의 값이 맞을 때만 인정한다."""
    digits = [re.sub(r"\.0$", "", v) for v in text]
    if len(digits) < 20 or not all(v.isdigit() for v in digits):
        return None
    if sum(len(v) == 16 and _is_card(v) for v in digits) >= 0.8 * len(digits):
        return "카드번호"
    long = [v.zfill(13) for v in digits if 11 <= len(v) <= 13]  # 숫자로 읽으면 2000년대생의 앞자리 0 이 사라진다
    if len(long) >= 0.8 * len(digits) and sum(_is_rrn(v) for v in long) >= 0.8 * len(digits):
        born = {v[:6] for v in long}  # 같은 날 찍힌 시각이면 앞 여섯 자리가 몇 가지뿐이다
        if sum(_is_barcode(v) for v in long) < 0.8 * len(long) and len(born) >= 0.2 * len(long):
            return "주민번호"
    return None


def pii_kind(name: str, values: Iterable[Any]) -> str | None:
    """열 하나가 어떤 개인정보인지. 아니면 None. values 는 서로 다른 값 몇백 개면 충분하다."""
    text = [str(v).strip() for v in values if v is not None and str(v).strip()]
    plain = re.compile(r"[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?")  # 크기를 뜻하는 숫자. 010-1234-5678 은 아니다
    is_text = any(not plain.fullmatch(v) for v in text)
    base = _base_name(name)
    for kind, pattern in _NAME_RULES:
        if not (pattern.search(name) or pattern.search(base)):
            continue
        if kind == "생년월일":  # 'birth_date' 처럼 '날짜'로 끝나도 생년월일이다 — 값이 날짜·연도여야 한다
            if text and sum(bool(_BIRTH_VALUE.match(v)) for v in text) >= 0.8 * len(text):
                return kind
            continue
        if _ABOUT.search(base):
            continue
        if kind in ("전화번호", "주민번호"):  # 번호다운 값이 있어야 한다 — '전화 있음/없음' 같은 열은 개인정보가 아니다
            if sum(len(re.sub(r"\D", "", v)) >= 6 for v in text) >= 0.3 * len(text):
                return kind
        elif kind == "이메일":
            if sum("@" in v for v in text) >= 0.3 * max(1, len(text)):
                return kind
        elif is_text and len(set(text)) > 2:
            return kind
    if not text:
        return None
    if not is_text:
        # 01012345678 처럼 0 으로 시작하는 휴대폰 번호는 글자로 남아 있다
        if sum(bool(re.fullmatch(r"01[016789]\d{7,8}", v)) for v in text) >= 0.8 * len(text):
            return "전화번호"
        return _number_kind(text)
    for kind, pattern in _VALUE_RULES:
        found = _has_rrn if kind == "주민번호" else pattern.search
        if sum(bool(found(v)) for v in text) >= max(1, 0.02 * len(text)):
            return kind
    if _PERSON_HINT.search(base) and len(text) >= 3:
        # 두 글자 이름만 있는 열은 '차장·이사·전무' 같은 말과 구별되지 않는다 — 세 글자 이름이 함께 있어야 한다
        korean = sum(bool(_ANY_KOREAN_NAME.match(v)) for v in text) >= 0.6 * len(text)
        if korean and sum(bool(_KOREAN_NAME.match(v)) for v in text) >= 0.4 * len(text):
            return "이름"
        if sum(bool(_LATIN_NAME.match(v) or _CAPITAL_NAME.match(v)) for v in text) >= 0.6 * len(text):
            return "이름"
    if _are_korean_names(text) or _are_roman_korean_names(text):
        return "이름"
    # 한 칸에 두세 사람을 이어 적은 열('김민수, 이서연') — 나눈 조각이 사람 이름이다
    pieces = [p for v in text for p in _MANY.split(v) if p]
    if len(pieces) >= 1.2 * len(text) and (_are_korean_names(pieces[:2000]) or _are_roman_korean_names(pieces[:2000])):
        return "이름"
    if len(text) >= 20 and sum(bool(_KOREAN_NAME.match(v)) for v in text) / len(text) >= 0.9:
        return "이름"
    if sum(bool(_KOREAN_ADDRESS.search(v)) for v in text) / len(text) >= 0.5:
        return "주소"
    return None


def find_pii_columns(df: Any, *, sample: int = 500) -> dict[str, str]:
    """표 → {열 이름: 개인정보 종류}."""
    out = {}
    for c in df.columns:
        kind = pii_kind(str(c), df[c].dropna().head(20_000).unique()[:sample])
        if kind:
            out[str(c)] = kind
    return out


def mask_text(text: str) -> str:
    """글 속에 섞인 이메일·주민번호·전화·카드번호를 가린다."""
    for kind, pattern in _VALUE_RULES:
        text = pattern.sub(f"<{kind}>", text)
    return text


class Masker:
    """표본을 AI·화면에 내보내기 전에 가린다. 한 번의 진단 안에서는 같은 값이 같은 가명이 된다."""

    def __init__(self, pii_columns: Mapping[str, str]) -> None:
        self._kinds = dict(pii_columns)
        self._seen: dict[str, dict[str, int]] = {}

    def hides(self, column: str) -> bool:
        return column in self._kinds

    def kind(self, column: str) -> str | None:
        return self._kinds.get(column)

    def value(self, column: str, value: Any, *, limit: int = 60) -> Any:
        if value is None or (isinstance(value, (bool, int, float)) and column not in self._kinds):
            return value
        kind = self._kinds.get(column)
        if kind is None:
            return mask_text(redact(str(value))[0])[:limit]
        seen = self._seen.setdefault(column, {})
        return f"<{kind}_{seen.setdefault(str(value), len(seen) + 1)}>"

    def rows(self, records: list[dict[str, Any]], *, limit: int = 60) -> list[dict[str, Any]]:
        return [{str(k): self.value(str(k), v, limit=limit) for k, v in r.items()} for r in records]
