"""ada.security.jwt — JWT 발급/검증 (R-707).

알고리즘 결정 우선순위 (decode 는 둘 다 허용):
    1) settings.jwt_algo == 'RS256' 이고 RS 키 로드 성공 → RS256
    2) 그 외 → HS256 (개발 fallback)

키 로드:
    - 환경변수 JWT_PRIVATE_KEY / JWT_PUBLIC_KEY (PEM) — scripts/security/jwt_keygen.sh 로 생성
    - 없으면 HS256 으로 fallback
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Optional

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from ada.core.config import settings
from ada.core.logger import get_logger

_log = get_logger("jwt")
security = HTTPBearer(auto_error=False)


# ----- 키 로드 ----------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_rs_keys() -> dict[str, str]:
    """환경변수(JWT_PRIVATE_KEY / JWT_PUBLIC_KEY)에서 RS256 키 PEM 로드. 없으면 빈 dict."""
    priv = os.environ.get("JWT_PRIVATE_KEY", "")
    pub = os.environ.get("JWT_PUBLIC_KEY", "")
    if priv and pub:
        return {"private_key": priv, "public_key": pub}

    return {}


def _effective_algo() -> str:
    """현재 설정 + 키 로드 가능 여부로 결정된 실효 알고리즘."""
    if (settings.jwt_algo or "").upper() == "RS256" and _load_rs_keys().get("private_key"):
        return "RS256"
    return "HS256"


def _sign_key() -> str:
    if _effective_algo() == "RS256":
        return _load_rs_keys()["private_key"]
    return settings.jwt_secret


# 운영 전환 기간에는 RS256·HS256 두 알고리즘 모두 허용한다.
# decode_token() 이 (key, algo) 쌍 리스트를 직접 만들어 시도하므로
# 별도의 _verify_keys() 헬퍼는 두지 않는다 (호출처 없는 데드코드 제거 — Day 5).


# ----- public API -------------------------------------------------------------
def create_access_token(
    *,
    sub: str,
    role: str = "analyst",
    expires_minutes: Optional[int] = None,
) -> str:
    exp = datetime.now(timezone.utc) + timedelta(
        minutes=expires_minutes or settings.jwt_expire_min,
    )
    payload = {
        "sub": sub,
        "role": role,
        "exp": exp,
        "iat": datetime.now(timezone.utc),
        "iss": "ada",
    }
    algo = _effective_algo()
    return jwt.encode(payload, _sign_key(), algorithm=algo)


def decode_token(token: str) -> dict[str, Any]:
    """다중 알고리즘 + 다중 키 검증. RS256/HS256 각 키-알고리즘 쌍을 시도."""
    rs = _load_rs_keys()
    # (key, algo) 쌍 — 알고리즘이 키 종류와 맞을 때만 시도해 JWKError 회피.
    pairs: list[tuple[str, str]] = []
    if rs.get("public_key"):
        pairs.append((rs["public_key"], "RS256"))
    pairs.append((settings.jwt_secret, "HS256"))

    last_err: Exception | None = None
    for key, algo in pairs:
        try:
            return jwt.decode(token, key, algorithms=[algo])
        except Exception as e:
            last_err = e
            continue
    raise JWTError(f"decode_failed: {last_err}")


async def get_current_user(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> dict[str, Any]:
    if creds is None or not creds.credentials:
        raise HTTPException(401, detail="missing bearer")
    try:
        payload = decode_token(creds.credentials)
    except JWTError as e:
        raise HTTPException(401, detail=f"invalid token: {e}")
    return {
        "user_id": payload.get("sub"),
        "role": payload.get("role", "analyst"),
    }


def reset_key_cache() -> None:
    """테스트/로테이션 시 호출 — 키 재로드 강제."""
    _load_rs_keys.cache_clear()
