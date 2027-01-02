"""같은 값을 넣으면 같은 답이 나오는 계산을 한 번만 한다.

1단계는 답을 들을 때마다 표를 처음부터 다시 본다. 값이 그대로인 열까지 매번 다시 재면 큰 표에서 몇 분이 걸린다.
열의 내용(값·형식·행 번호)이 완전히 같을 때만 앞의 답을 쓴다. 한 칸이라도 다르면 다시 계산한다.
"""

from __future__ import annotations

import copy
import functools
import hashlib
from collections import OrderedDict
from collections.abc import Callable
from threading import Lock
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_names import get_known_meanings

KEEP = 600  # 열 100개에 검사 여섯 가지
_answers: OrderedDict[bytes, Any] = OrderedDict()
_lock = Lock()
F = TypeVar("F", bound=Callable[..., Any])


def cache_by_content(fn: F) -> F:
    """값으로 정해지는 계산에만 쓴다. 답은 복사해 돌려주어 받은 쪽이 고쳐도 다음 답이 달라지지 않는다."""

    @functools.wraps(fn)
    def run_or_reuse(*args: Any, **kwargs: Any) -> Any:
        try:
            key = _make_key(fn, args, kwargs)
        except (TypeError, ValueError):  # 내용을 견줄 수 없는 값 — 그냥 계산한다
            return fn(*args, **kwargs)
        with _lock:
            if key in _answers:
                _answers.move_to_end(key)
                return copy.deepcopy(_answers[key])
        answer = fn(*args, **kwargs)
        with _lock:
            _answers[key] = copy.deepcopy(answer)
            while len(_answers) > KEEP:
                _answers.popitem(last=False)
        return answer

    return run_or_reuse  # type: ignore[return-value]


def _make_key(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> bytes:
    h = hashlib.blake2b(f"{fn.__module__}.{fn.__qualname__}".encode(), digest_size=20)
    _add_to_hash(h, get_known_meanings())  # 열의 뜻을 알게 되면 같은 값도 다르게 볼 수 있다
    for a in (*args, *(x for k in sorted(kwargs) for x in (k, kwargs[k]))):
        _add_to_hash(h, a)
    return h.digest()


def _add_to_hash(h: Any, a: Any) -> None:
    if isinstance(a, pd.DataFrame):
        h.update(f"표{len(a.columns)}".encode())
        for i, c in enumerate(a.columns):
            _add_to_hash(h, c)
            _add_values(h, a.iloc[:, i])
        _add_index(h, a.index)
    elif isinstance(a, pd.Series):
        _add_to_hash(h, a.name)
        _add_values(h, a)
        _add_index(h, a.index)
    elif a is None or isinstance(a, str | int | float | bool | bytes):
        h.update(f"|{type(a).__name__}:{a!r}".encode())
    elif isinstance(a, np.generic):
        _add_to_hash(h, a.item())
    elif isinstance(a, list | tuple):
        h.update(f"|{type(a).__name__}{len(a)}".encode())
        for x in a:
            _add_to_hash(h, x)
    elif isinstance(a, dict):
        h.update(f"|dict{len(a)}".encode())
        for k, v in a.items():
            _add_to_hash(h, k)
            _add_to_hash(h, v)
    else:
        raise TypeError(type(a).__name__)


def _add_values(h: Any, s: pd.Series) -> None:
    h.update(f"|{s.dtype}{len(s)}".encode())
    if isinstance(s.dtype, pd.CategoricalDtype):  # 종류의 순서도 내용이다
        _add_to_hash(h, [*map(str, s.cat.categories), s.cat.ordered])
    if isinstance(s.dtype, np.dtype) and s.dtype.kind in "biufmM":
        h.update(np.ascontiguousarray(s.to_numpy()).tobytes())
        return
    if s.dtype == object:  # 1 과 '1' 이 섞인 열은 글자로 바꾸면 같아 보인다
        if any(not (isinstance(v, str) or v is None or v != v) for v in pd.unique(s)):
            raise TypeError("여러 형식이 섞인 열")
    h.update(pd.util.hash_pandas_object(s, index=False).to_numpy().tobytes())


def _add_index(h: Any, index: pd.Index) -> None:
    if isinstance(index, pd.RangeIndex):
        h.update(f"|{index.start}:{index.stop}:{index.step}".encode())
    else:
        h.update(pd.util.hash_pandas_object(index).to_numpy().tobytes())
