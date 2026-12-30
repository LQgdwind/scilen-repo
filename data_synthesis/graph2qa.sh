#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
GEN_SCRIPT="${WORK_DIR}/gen_qa_from_subgraphs.py"
SUBGRAPH_FILE="${1:?Provide a split JSONL file}"
OUT_DIR="${2:?Provide a new output directory for this task and split}"
mkdir -p "$(dirname "$OUT_DIR")"
test -s "$SUBGRAPH_FILE" || { echo "Missing or empty subgraph input" >&2; exit 1; }
: "${MATRIX_BASE_URL:?Set MATRIX_BASE_URL}"
: "${MATRIX_API_KEY:?Set MATRIX_API_KEY}"
mkdir "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
TOTAL_SUBGRAPHS=$(awk 'END {print NR}' "$SUBGRAPH_FILE")
[[ $TOTAL_SUBGRAPHS -gt 0 ]] || exit 1
SEGMENTS=$((TOTAL_SUBGRAPHS < 16 ? TOTAL_SUBGRAPHS : 16))
SEGMENT_SIZE=$((TOTAL_SUBGRAPHS / SEGMENTS))

MODELS=(
  "claude-3-5-sonnet-20241022"
  "claude-3-7-sonnet-20250219"
  "claude-opus-4-1-20250805"
  "claude-opus-4-20250514"
  "claude-sonnet-4-20250514"
  "claude-sonnet-4-5-20250929"
  "gemini-2.0-flash"
  "gpt-4-turbo-2024-04-09"
  "gpt-4.1-2025-04-14"
  "gpt-4.1-mini-2025-04-14"
  "gpt-4o-2024-08-06"
  "gpt-4o-2024-11-20"
  "gpt-4o-mini-2024-07-18"
  "gpt-5-2025-08-07"
  "gpt-5-chat-2025-08-07"
  "gpt-5-mini-2025-08-07"
  "gpt-5.1"
  "gpt-5.1-chat"
  "o3-2025-04-16"
  "o3-mini-2025-01-31"
  "gpt-5.2"
  "gpt-5.2-chat"
)
NUM_MODELS=${#MODELS[@]}

mkdir -p "${OUT_DIR}/seg"
mkdir -p "${OUT_DIR}/qa"

echo "========== Stage 1: Splitting Subgraph File =========="

prepare_segment() {
    local segment_index=$1
    local start_line=$((segment_index * SEGMENT_SIZE + 1))
    local end_line=$(( (segment_index + 1) * SEGMENT_SIZE ))
    if (( segment_index == SEGMENTS - 1 )); then
        end_line=${TOTAL_SUBGRAPHS}
    fi
    local part_file="${OUT_DIR}/seg/paper_subgraphs_textual_seg${segment_index}.jsonl"

    echo "[Split] Generating Segment ${segment_index} (${start_line}-${end_line})..."
    sed -n "${start_line},${end_line}p" "${SUBGRAPH_FILE}" > "${part_file}"
}

for seg in $(seq 0 $((SEGMENTS-1))); do
    prepare_segment "$seg"
done
wait

echo "========== All segments generated. Starting QA generation =========="

run_for_segment_and_model() {
  local segment_index=$1
  local model_index=$2

  local model_name="${MODELS[$model_index]}"
  local safe_model_name=$(echo "${model_name}" | sed 's/[^A-Za-z0-9_-]/_/g')
  local part_file="${OUT_DIR}/seg/paper_subgraphs_textual_seg${segment_index}.jsonl"

  local k=$((model_index + 1))
  local seg_model_file="${OUT_DIR}/seg/paper_subgraphs_textual_seg${segment_index}_m${model_index}.jsonl"

  awk -v n="${NUM_MODELS}" -v k="${k}" '{
    if (NR % n == k % n) print $0
  }' "${part_file}" > "${seg_model_file}"

  local model_subgraphs=$(wc -l < "${seg_model_file}")

  if (( model_subgraphs == 0 )); then
    echo "[WARN] Model ${model_name} has 0 subgraphs in segment ${segment_index} (Check Logic!)"
    return 0
  fi

  local out_file="${OUT_DIR}/qa/${safe_model_name}_seg${segment_index}_paper_qa.jsonl"

  python "${GEN_SCRIPT}" \
    --work_dir "${WORK_DIR}" \
    --max_subgraphs "${model_subgraphs}" \
    --max_qa_per_subgraph 1 \
    --max_turns 10 \
    --llm_model "${model_name}" \
    --subgraph_file "${seg_model_file}" \
    --output_file "${out_file}"
}

pids=()
failed=0
wait_batch() {
  local pid
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  pids=()
}

for ((seg=0; seg<SEGMENTS; seg++)); do
  for ((mid=0; mid<NUM_MODELS; mid++)); do
    run_for_segment_and_model "$seg" "$mid" &
    pids+=("$!")
    if (( ${#pids[@]} >= ${QA_WORKERS:-8} )); then wait_batch; fi
  done
done

wait_batch
if (( failed )); then exit 1; fi
echo "========== All Done =========="
