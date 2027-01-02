#!/bin/bash
# Claude Code 가 파일을 고칠 때마다 도는 빠른 검사(4~9초). 고친 파일이 든 폴더(원본이나 작업 사본)에서 돌린다.
# 훅이 표준 입력으로 준 내용에서 고친 파일의 경로를 읽는다. 파이썬 파일이 아니면 아무것도 하지 않는다.
home="$(cd "$(dirname "$0")" && pwd)"
bin="$home/.venv/bin"
file="$("$bin/python" -c 'import json, sys; print(json.load(sys.stdin).get("tool_input", {}).get("file_path", ""))' 2>/dev/null)"
[[ "$file" == "$home"/*.py && -f "$file" ]] || exit 0

root="$(dirname "$file")"
while [[ "$root" != "$home" && ! -f "$root/tests/test_code_rules.py" ]]; do root="$(dirname "$root")"; done
[[ -f "$root/tests/test_code_rules.py" ]] || exit 0
[[ "$root" == "$home" && "$file" == "$home/.debate/"* ]] && exit 0 # 기준 시험이 없는 임시 글

cd "$root" || exit 1
"$bin/ruff" check --no-cache --force-exclude "$file" || exit 1
"$bin/python" -m pytest -q -p no:cacheprovider \
    tests/test_code_rules.py tests/test_naming_rules.py
