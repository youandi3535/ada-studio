#!/usr/bin/env bash
# =============================================================
# scripts/restore_backup.sh — 로컬 백업 복원
#
# 사용법 (저장소 루트에서):
#   scripts/restore_backup.sh backups/ada-db-YYYYMMDD-HHMMSS.dump [backups/ada-files-YYYYMMDD-HHMMSS.tar.gz]
#
# 하는 일
#   1) 앱 컨테이너(api·frontend·워커)를 멈춘다 (postgres·redis 는 그대로).
#   2) DB 덤프를 pg_restore --clean 으로 덮어쓴다 (postgres 컨테이너 안의 pg_restore 16 사용).
#   3) 파일 압축본을 주면 파일 저장소(ada_files 볼륨)를 비우고 그 내용으로 채운다.
#   4) 앱 컨테이너를 다시 띄운다.
# 지금 DB·파일은 덮어써진다. 필요하면 먼저 백업을 한 번 더 받아 둔다.
# =============================================================
set -euo pipefail

DUMP="${1:-}"
FILES="${2:-}"
if [[ -z "$DUMP" || ! -f "$DUMP" ]]; then
  echo "사용법: $0 <db 덤프 파일> [파일 압축본]" >&2
  exit 1
fi
if [[ -n "$FILES" && ! -f "$FILES" ]]; then
  echo "파일 압축본이 없습니다: $FILES" >&2
  exit 1
fi

# 상대 경로는 지금 위치 기준이므로, docker/ 로 옮기기 전에 절대 경로로 바꾼다.
abs_path() { local d; d="$(cd "$(dirname "$1")" && pwd)" || return 1; echo "$d/$(basename "$1")"; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DUMP_ABS="$(abs_path "$DUMP")"
FILES_ABS=""
if [[ -n "$FILES" ]]; then
  FILES_ABS="$(abs_path "$FILES")"
fi
cd "$ROOT/docker" || exit 1
COMPOSE=(docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.local.yml --profile core)

echo "SHA256 (backup_catalog 의 값과 비교하세요):"
shasum -a 256 "$DUMP_ABS" ${FILES_ABS:+"$FILES_ABS"} || true

echo "앱 컨테이너 정지..."
"${COMPOSE[@]}" stop api frontend worker-pipeline worker-guardian

echo "DB 복원..."
"${COMPOSE[@]}" exec -T postgres sh -c \
  'pg_restore --clean --if-exists --no-owner -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < "$DUMP_ABS"

if [[ -n "$FILES_ABS" ]]; then
  echo "파일 저장소 복원..."
  "${COMPOSE[@]}" run --rm --no-deps -T -v "$FILES_ABS:/restore.tar.gz:ro" --entrypoint sh worker-pipeline -c \
    'set -e; test -f /restore.tar.gz; tar -tzf /restore.tar.gz >/dev/null; find /app/storage -mindepth 1 -delete; tar -xzf /restore.tar.gz -C /app/storage --strip-components=1'
fi

echo "앱 컨테이너 시작..."
"${COMPOSE[@]}" up -d --remove-orphans
echo "복원 완료."
