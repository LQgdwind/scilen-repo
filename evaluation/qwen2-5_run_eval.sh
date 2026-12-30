#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
exec "${PYTHON:-python3}" "$here/qwen2-5-eval.py" --mode eval \
    --qa_path "${1:?Provide a QA JSONL file}" --out_path "${2:?Provide an output path}" \
    --workers "${3:-1}" --seed "${4:-0}"
