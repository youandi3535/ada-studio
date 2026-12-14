#!/usr/bin/env bash
# jwt_keygen.sh — RS256 키쌍 생성.
# 출력: jwt_private.pem, jwt_public.pem (현재 디렉토리)
#
# 사용:
#   bash scripts/security/jwt_keygen.sh
#
# 생성 후 환경변수(JWT_ALGO=RS256, JWT_PRIVATE_KEY, JWT_PUBLIC_KEY)로 주입한다.
# 키가 없으면 ada/security/jwt.py 는 HS256 으로 동작.

set -euo pipefail

PRIV="${JWT_PRIVATE_KEY_PATH:-./jwt_private.pem}"
PUB="${JWT_PUBLIC_KEY_PATH:-./jwt_public.pem}"

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "RS256 키쌍 생성 — $PRIV / $PUB"
command -v openssl >/dev/null || { echo "openssl 미설치"; exit 1; }

# 2048 bit (운영은 4096 권장)
openssl genrsa -out "$PRIV" 2048 2>/dev/null
openssl rsa -in "$PRIV" -pubout -out "$PUB" 2>/dev/null
chmod 600 "$PRIV"
chmod 644 "$PUB"
log "OK — 키 생성 완료. 환경변수 export 예시:"
echo "export JWT_ALGO=RS256"
echo "export JWT_PRIVATE_KEY=\"\$(cat $PRIV)\""
echo "export JWT_PUBLIC_KEY=\"\$(cat $PUB)\""
