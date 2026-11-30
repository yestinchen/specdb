#!/usr/bin/env bash
# Serve one local model with vLLM on one GPU (`vllm` env).
#   MODEL=qwen9b|qwen3_14b|qwen25_32b|coder7b|llama8b [GPU=0] [PORT=...] bash scripts/serve.sh [stop]
#   qwen9b                 Qwen3.5-9B, contract extractor (:8003)
#   qwen3_14b, qwen25_32b  blind solvers for the benchmark screen (:8010)
#   coder7b, llama8b       candidate writers (:8005, :8004)
# Fine-tuned extractor: MODEL_DIR=data/models/<dir> NAME=<served name> PORT=8010 bash scripts/serve.sh
set -euo pipefail
cd "$(dirname "$0")/.."
HUB=${HF_HOME:-$HOME/.cache/huggingface}/hub
snap() { ls -d "$HUB"/models--$1/snapshots/* | head -1; }
EXTRA=()
QWEN_NO_THINK=(--reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}')
if [[ -n "${MODEL_DIR:-}" ]]; then
  SNAP=$MODEL_DIR; NAME=${NAME:?set NAME}; PORT=${PORT:-8010}; MAXLEN=65536; EXTRA=("${QWEN_NO_THINK[@]}")
else
  case "${MODEL:?set MODEL}" in
    qwen9b)     SNAP=$(snap Qwen--Qwen3.5-9B); NAME=qwen3.5-9b; PORT=${PORT:-8003}; MAXLEN=65536
                EXTRA=(--language-model-only "${QWEN_NO_THINK[@]}") ;;
    qwen3_14b)  SNAP=$(snap Qwen--Qwen3-14B-AWQ); NAME=qwen3-14b; PORT=${PORT:-8010}; EXTRA=("${QWEN_NO_THINK[@]}") ;;
    qwen25_32b) SNAP=$(snap Qwen--Qwen2.5-32B-Instruct-AWQ); NAME=qwen2.5-32b; PORT=${PORT:-8010}; UTIL=0.92 ;;
    coder7b)    SNAP=$(snap Qwen--Qwen2.5-Coder-7B-Instruct); NAME=qwen2.5-coder-7b; PORT=${PORT:-8005} ;;
    llama8b)    SNAP=$(snap meta-llama--Llama-3.1-8B-Instruct); NAME=llama3.1-8b; PORT=${PORT:-8004} ;;
    *) echo "unknown MODEL $MODEL" >&2; exit 2 ;;
  esac
fi
if [ "${1:-}" = stop ]; then
  for p in $(pgrep -f "vllm serve .*--port $PORT"); do kill "$p"; done
  while pgrep -f "vllm serve .*--port $PORT" >/dev/null; do sleep 2; done
  echo "stopped :$PORT"; exit 0
fi
mkdir -p data/logs/serve
LOG=data/logs/serve/$NAME.log
CUDA_VISIBLE_DEVICES=${GPU:-0} setsid nohup ${VLLM:-vllm} serve "$SNAP" --host 0.0.0.0 --port "$PORT" \
  --served-model-name "$NAME" --gpu-memory-utilization ${UTIL:-0.85} --max-model-len ${MAXLEN:-32768} --dtype auto \
  --enforce-eager "${EXTRA[@]}" > "$LOG" 2>&1 < /dev/null &
until curl -sf "localhost:$PORT/v1/models" | grep -q "\"$NAME\""; do
  grep -qiE "initialization failed|Error:|out of memory" "$LOG" && { tail -20 "$LOG"; exit 1; }
  sleep 10
done
echo "$NAME :$PORT up on GPU ${GPU:-0}"
