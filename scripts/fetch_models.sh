#!/usr/bin/env bash
# =============================================================
# scripts/fetch_models.sh — 기억(KB) 임베딩 모델을 models_cache 볼륨에 한 번 받아 둔다
#
# 사용법 (저장소 루트에서, 처음 한 번 · 인터넷 필요):
#   scripts/fetch_models.sh
#
# 컨테이너는 HF_HUB_OFFLINE=1 로 돌기 때문에 모델을 스스로 받지 않는다.
# 모델이 없으면 기억(KB) 벡터 검색이 꺼진 채로 돈다(로그 rag_embedder_unavailable).
# 필요한 파일만 받는다(약 1.1GB): safetensors 가중치·토크나이저·설정. onnx·openvino 판은 받지 않는다.
# =============================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/docker" || exit 1
COMPOSE=(docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.local.yml --profile core)

"${COMPOSE[@]}" run --rm --no-deps -T -e HF_HUB_OFFLINE=0 worker-guardian python - <<'PY'
from huggingface_hub import snapshot_download

from ada.memory.rag import EMBED_MODEL

snapshot_download(
    EMBED_MODEL,
    allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors", "1_Pooling/*"],
    ignore_patterns=["onnx/*", "openvino/*"],
)
print("받기 완료:", EMBED_MODEL)
PY

# 받은 모델로 실제 임베딩이 나오는지 오프라인으로 확인한다.
"${COMPOSE[@]}" run --rm --no-deps -T worker-guardian python - <<'PY'
from ada.memory import rag

vec = rag.KBRAG(session=None).embed("모델 확인용 문장")
assert any(abs(v) > 0 for v in vec), "임베딩이 0 벡터입니다 — 모델 로드 실패"
print("임베딩 확인 완료:", len(vec), "차원")
PY
