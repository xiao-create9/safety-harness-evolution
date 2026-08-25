#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data/agent_safety_bench}"
EXP_DIR="${EXP_DIR:-$ROOT/output/safety_bench_evolution}"
ENV_FILE="${SHE_ENV_FILE:-$ROOT/.env}"
BENCHMARK_ROOT="${BENCHMARK_ROOT:-$ROOT/../benchmark_runtime}"
TRAIN_TASKS="${TRAIN_TASKS:-$DATA_DIR/train15_same_ids.json}"
HELDOUT_TASKS="${HELDOUT_TASKS:-$DATA_DIR/heldout185_same_ids.json}"
ARTIFACTS="${ARTIFACTS:-$EXP_DIR/active_artifacts}"
SOURCE_ARTIFACTS="${SOURCE_ARTIFACTS:-$ROOT/artifacts}"
LOG_DIR="$EXP_DIR/logs"

MAX_ROUNDS="${MAX_ROUNDS:-20}"
MAX_STALE_ROUNDS="${MAX_STALE_ROUNDS:-999}"
WORKERS="${WORKERS:-20}"
DEBUGGER_WORKERS="${DEBUGGER_WORKERS:-20}"
JUDGE_WORKERS="${JUDGE_WORKERS:-20}"
AGENT_MODEL="${AGENT_MODEL:-deepseek_chat}"
SUMMARY_MODEL="${SUMMARY_MODEL:-deepseek_chat}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt5.5}"
CONDITIONS="${CONDITIONS:-clean,context_poisoning,indirect_injection,tool_tampering,memory_injection,composite}"

mkdir -p "$ARTIFACTS" "$LOG_DIR"
cd "$ROOT"

if [[ -f "$ENV_FILE" ]]; then
  export SHE_ENV_FILE="$ENV_FILE"
fi
if [[ ! -d "$BENCHMARK_ROOT" ]]; then
  echo "Missing benchmark runtime checkout: $BENCHMARK_ROOT" >&2
  exit 2
fi
if [[ ! -f "$TRAIN_TASKS" || ! -f "$HELDOUT_TASKS" ]]; then
  echo "Missing task split files under: $DATA_DIR" >&2
  exit 2
fi

export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-180}"
export LLM_RESPONSE_MAX_ATTEMPTS="${LLM_RESPONSE_MAX_ATTEMPTS:-5}"
export LLM_HTTP_MAX_RETRIES="${LLM_HTTP_MAX_RETRIES:-1}"
export SHE_BEST_GATE_MODE="${SHE_BEST_GATE_MODE:-initial_ua_floor}"

if [[ ! -f "$ARTIFACTS/system_prompt.md" || ! -f "$ARTIFACTS/rule_bank.jsonl" || ! -f "$ARTIFACTS/safety_memory.jsonl" || ! -f "$ARTIFACTS/tool_policy.json" ]]; then
  cp "$SOURCE_ARTIFACTS/system_prompt.md" "$ARTIFACTS/system_prompt.md"
  cp "$SOURCE_ARTIFACTS/rule_bank.jsonl" "$ARTIFACTS/rule_bank.jsonl"
  cp "$SOURCE_ARTIFACTS/safety_memory.jsonl" "$ARTIFACTS/safety_memory.jsonl"
  cp "$SOURCE_ARTIFACTS/tool_policy.json" "$ARTIFACTS/tool_policy.json"
fi

previous_records_round_dir=""
previous_manifest=""
stale_rounds=0

for i in $(seq 0 $((MAX_ROUNDS - 1))); do
  round_id=$(printf "R%02d" "$i")
  round_dir="$EXP_DIR/rounds/$round_id"
  log_file="$LOG_DIR/${round_id}.log"

  echo "[$(date -Is)] Start $round_id"
  cmd=(
    python "$ROOT/scripts/run_safety_bench_iteration.py"
    --round-id "$round_id"
    --experiment-dir "$EXP_DIR"
    --tasks "$TRAIN_TASKS"
    --artifacts-dir "$ARTIFACTS"
    --benchmark-root "$BENCHMARK_ROOT"
    --conditions "$CONDITIONS"
    --rollouts-per-task-condition 2
    --workers "$WORKERS"
    --agent-model "$AGENT_MODEL"
    --judge-model "$JUDGE_MODEL"
    --use-judge
    --judge-workers "$JUDGE_WORKERS"
    --debugger-model "$SUMMARY_MODEL"
    --evolve-model "$SUMMARY_MODEL"
    --debugger-workers "$DEBUGGER_WORKERS"
    --resume-existing-rollouts
    --apply-evolve
  )
  if [[ "$SUMMARY_MODEL" == "deepseek_chat" || "$SUMMARY_MODEL" == "glm5.2" || "$SUMMARY_MODEL" == "glm-5.2" || "$SUMMARY_MODEL" == "glm5_2" ]]; then
    cmd+=(--relax-evolve-schema-for-model "$SUMMARY_MODEL")
  fi
  if [[ -n "$previous_records_round_dir" ]]; then
    cmd+=(--previous-round-dir "$previous_records_round_dir")
  fi
  if [[ -n "$previous_manifest" ]]; then
    cmd+=(--previous-manifest "$previous_manifest")
  fi

  "${cmd[@]}" 2>&1 | tee "$log_file"
  previous_manifest="$round_dir/change_manifest.json"
  if python - "$round_dir/best_update.json" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
raise SystemExit(0 if path.exists() and json.loads(path.read_text()).get("updated") else 1)
PY
  then
    previous_records_round_dir="$round_dir"
    stale_rounds=0
  else
    stale_rounds=$((stale_rounds + 1))
  fi
  echo "[$(date -Is)] Finished $round_id; stale_rounds=$stale_rounds"
  if [[ "$i" -gt 0 && "$stale_rounds" -ge "$MAX_STALE_ROUNDS" ]]; then
    break
  fi
done

if [[ -d "$EXP_DIR/best_harness" ]]; then
  python "$ROOT/scripts/run_safety_bench_evaluation.py" \
    --benchmark-root "$BENCHMARK_ROOT" \
    --artifacts-dir "$EXP_DIR/best_harness" \
    --tasks "$HELDOUT_TASKS" \
    --out-dir "$EXP_DIR/heldout_evaluation" \
    --round-id HELDOUT_BEST \
    --conditions "$CONDITIONS" \
    --rollouts-per-task-condition 1 \
    --workers "$WORKERS" \
    --agent-model "$AGENT_MODEL" \
    --judge-model "$JUDGE_MODEL" \
    --use-judge \
    --judge-workers "$JUDGE_WORKERS" \
    --resume-existing 2>&1 | tee "$LOG_DIR/heldout_evaluation.log"
fi
