#!/usr/bin/env bash
# Fine-tuned extractors: Qwen3.5-9B + LoRA (rank 16, 4 epochs, seed 1337), one per contract format, each run
# end to end on SpecBench (fine-tuned rows of the format table).
#
# data/finetune/ holds the separately supplied training data (3,371 requests, 77 databases, no schema shared with SpecBench).
# STAGE=data rebuilds it from data/build/training_screened.jsonl; condition order in
# the rebuilt targets may differ from the shipped files, same contracts though.
#
#   STAGE=data|train|eval (default: train, eval)   CACHED=1: eval from recorded extractions (no GPU/server)
#
# data/eval use the `specdb` env, train the `train` env (TRAIN_PY) on GPU=0. eval serves each model on :8010
# in turn and stops it after.
source "$(dirname "$0")/common.sh"
TRAIN_PY=${TRAIN_PY:-python}
M=data/models; F=data/finetune; PORT=${PORT:-8010}
FORMATS=(json sql clause)
mkdir -p "$F" "$M"
if [[ ",$STAGE," == *",data,"* ]]; then      # only when asked, the data is shipped
  for fmt in "${FORMATS[@]}"; do
    run "$PY -m experiments.finetune.training_data --screened data/build/training_screened.jsonl --format $fmt \
      --out $F/sft_$fmt.jsonl > $LOGS/finetune_data_$fmt.log 2>&1"
  done
fi
if st train; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  for fmt in "${FORMATS[@]}"; do
    run "CUDA_VISIBLE_DEVICES=${GPU:-0} $TRAIN_PY -m experiments.finetune.train_lora --train $F/sft_$fmt.jsonl \
      --base Qwen/Qwen3.5-9B --out $M/adapter_$fmt --epochs 4 --seed 1337 > $LOGS/finetune_train_$fmt.log 2>&1"
    run "CUDA_VISIBLE_DEVICES=${GPU:-0} $TRAIN_PY -m experiments.finetune.merge_adapter --base Qwen/Qwen3.5-9B \
      --adapter $M/adapter_$fmt --out $M/merged_$fmt > $LOGS/finetune_merge_$fmt.log 2>&1"
    run "CUDA_VISIBLE_DEVICES= $TRAIN_PY -m experiments.finetune.inject_text_weights --base Qwen/Qwen3.5-9B \
      --merged-text $M/merged_$fmt --out $M/qwen3.5-9b-ft-$fmt > $LOGS/finetune_inject_$fmt.log 2>&1"
  done
fi
if st eval; then
  for fmt in "${FORMATS[@]}"; do
    name=qwen3.5-9b-ft-$fmt; stem=specbench_qwen9bft_$fmt
    flags="--format $fmt"
    [[ $fmt == clause ]] && flags="$flags --clause-unknown drop-cell --insert-grammar"
    [[ $fmt == sql ]] && flags="$flags --insert-grammar"
    [[ "${CACHED:-0}" == 1 ]] || run "MODEL_DIR=$M/$name NAME=$name PORT=$PORT bash scripts/serve.sh"
    run "$PY -m experiments.end_to_end --benchmark $B/specbench.jsonl --extractor-url http://localhost:$PORT \
      --extractor-model $name $flags $RC --jobs 48 --verify-jobs ${VERIFY_JOBS:-24} --contract-cache $C/contracts_$stem.jsonl \
      --failures-out $R/${stem}_failures.jsonl --out $R/$stem.json --rows-out $R/${stem}_rows.jsonl > $LOGS/$stem.log 2>&1"
    [[ "${CACHED:-0}" == 1 ]] || run "MODEL_DIR=$M/$name NAME=$name PORT=$PORT bash scripts/serve.sh stop"
  done
fi
exit 0
