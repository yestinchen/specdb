#!/usr/bin/env bash
# Run SpecDB on SpecBench and SpecProgram, including contract formats and abstention.
#   STAGE=reference bash scripts/experiments.sh   checker evaluation without model calls
#   STAGE=specbench,formats bash scripts/experiments.sh
#   CACHED=1 bash scripts/experiments.sh          requires separately supplied extraction caches
# Fine-tuned extractors: scripts/finetune.sh.
source "$(dirname "$0")/common.sh"
if [[ "$STAGE" != all ]]; then
  IFS=',' read -ra stages <<< "$STAGE"
  for stage in "${stages[@]}"; do
    case "$stage" in
      specbench|formats|reference|gpt6luna|styles|specprogram|abstention) ;;
      *) echo "Unknown experiment stage: $stage" >&2; exit 2 ;;
    esac
  done
fi
URL=${URL:-http://localhost:8003}
API=https://api.openai.com
Q9="--extractor-url $URL --extractor-model qwen3.5-9b"
G6="--extractor-url $API --extractor-model gpt-6-luna"
VJ=${VERIFY_JOBS:-24}

e2e() {   # <benchmark file> <run name> <flags...>
  local bench=$1 name=$2; shift 2
  run "$PY -m experiments.end_to_end --benchmark $bench $* $RC --verify-jobs $VJ \
    --contract-cache $C/contracts_$name.jsonl --contract-sql-out $R/contract_sql_$name.jsonl \
    --failures-out $R/${name}_failures.jsonl --out $R/$name.json --rows-out $R/${name}_rows.jsonl > $LOGS/$name.log 2>&1"
}
st specbench && e2e $B/specbench.jsonl specbench_qwen9b_sql $Q9 --format sql --insert-grammar
if st formats; then
  e2e $B/specbench.jsonl specbench_qwen9b_clause $Q9 --format clause --clause-unknown drop-cell --insert-grammar
  e2e $B/specbench.jsonl specbench_qwen9b_json $Q9 --format json --constrained --insert-grammar
fi
if st reference; then
  run "$PY -m experiments.end_to_end --benchmark $B/specbench.jsonl --reference-contract --verify-jobs $VJ \
    --out $R/specbench_reference.json --rows-out $R/specbench_reference_rows.jsonl > $LOGS/specbench_reference.log 2>&1"
  run "$PY -m experiments.programs --benchmark $B/specprogram.jsonl --reference-contract --jobs $VJ \
    --out $R/specprogram_reference.json --rows-out $R/specprogram_reference_rows.jsonl > $LOGS/specprogram_reference.log 2>&1"
fi
if st gpt6luna; then
  api
  e2e $B/specbench.jsonl specbench_gpt6luna_sql $G6 --format sql --insert-grammar --jobs 48
fi
if st styles; then
  e2e $B/specbench_scenario.jsonl specbench_scenario_qwen9b_sql $Q9 --format sql --insert-grammar
  e2e $B/specbench_implicit.jsonl specbench_implicit_qwen9b_sql $Q9 --format sql --insert-grammar
fi
if st specprogram; then
  prog() {   # <run name> <extractor flags...>
    local name=$1; shift
    run "$PY -m experiments.programs --benchmark $B/specprogram.jsonl $* $RC --jobs $VJ \
      --contract-cache $C/contracts_$name.json --contract-sql-out $R/contract_sql_$name.jsonl \
      --out $R/$name.json --rows-out $R/${name}_rows.jsonl > $LOGS/$name.log 2>&1"
  }
  prog specprogram_qwen9b_sql $Q9
  api
  export LLM_REASONING_EFFORT=high      # gpt-6-luna program extraction runs at high effort
  prog specprogram_gpt6luna_sql $G6
  unset LLM_REASONING_EFFORT
fi
if st abstention; then
  A="$PY -m experiments.abstention"
  run "$A agree --benchmark $B/specbench.jsonl --rows $R/specbench_qwen9b_sql_rows.jsonl \
    --second-rows $R/specbench_qwen9b_clause_rows.jsonl --out $R/abstention_agree_explicit.jsonl > $LOGS/abstention_agree_explicit.log 2>&1"
  run "$A agree --benchmark $B/specbench_scenario.jsonl --rows $R/specbench_scenario_qwen9b_sql_rows.jsonl $RC \
    --second-cache $C/clause_readings_specbench_scenario.jsonl --url $URL \
    --out $R/abstention_agree_scenario.jsonl > $LOGS/abstention_agree_scenario.log 2>&1"
  for style in explicit scenario; do
    bench=specbench; [[ $style != explicit ]] && bench=specbench_$style
    run "$A support --name $style --benchmark $B/$bench.jsonl --rows $R/${bench}_qwen9b_sql_rows.jsonl --url $URL $RC \
      --cache $C/support_check.jsonl --out $R/abstention_support_$style.jsonl > $LOGS/abstention_support_$style.log 2>&1"
    run "$A report --name $style --benchmark $B/$bench.jsonl --rows $R/${bench}_qwen9b_sql_rows.jsonl \
      --agree $R/abstention_agree_$style.jsonl --support $R/abstention_support_$style.jsonl \
      --out $R/abstention_$style.json > $LOGS/abstention_$style.log 2>&1"
  done
  api
  run "$A agree --benchmark $B/specbench.jsonl --rows $R/specbench_gpt6luna_sql_rows.jsonl $RC \
    --second-cache $C/clause_readings_specbench_gpt6luna.jsonl --url $API --model gpt-6-luna \
    --out $R/abstention_agree_explicit_gpt6luna.jsonl > $LOGS/abstention_agree_explicit_gpt6luna.log 2>&1"
  run "$A support --name explicit --benchmark $B/specbench.jsonl --rows $R/specbench_gpt6luna_sql_rows.jsonl $RC \
    --url $API --model gpt-6-luna --cache $C/support_check_gpt6luna.jsonl \
    --out $R/abstention_support_explicit_gpt6luna.jsonl > $LOGS/abstention_support_explicit_gpt6luna.log 2>&1"
  run "$A report --name explicit --benchmark $B/specbench.jsonl --rows $R/specbench_gpt6luna_sql_rows.jsonl \
    --agree $R/abstention_agree_explicit_gpt6luna.jsonl --support $R/abstention_support_explicit_gpt6luna.jsonl \
    --out $R/abstention_explicit_gpt6luna.json > $LOGS/abstention_explicit_gpt6luna.log 2>&1"
  P="$PY -m experiments.program_abstention --benchmark $B/specprogram.jsonl"
  pabst() {   # <model tag> <model> <url>
    local tag=$1 model=$2 url=$3 first=$C/contracts_specprogram_$1_sql.json
    run "$P second --model-tag $tag --model $model --url $url $RC > $LOGS/program_abstention_second_$tag.log 2>&1"
    run "$P agree --model-tag $tag --first $first --jobs $VJ --out $R/program_abstention_agree_$tag.jsonl > $LOGS/program_abstention_agree_$tag.log 2>&1"
    run "$P support --model-tag $tag --first $first --model $model --url $url $RC \
      --out $R/program_abstention_support_$tag.jsonl > $LOGS/program_abstention_support_$tag.log 2>&1"
    run "$P report --model-tag $tag --rows $R/specprogram_${tag}_sql_rows.jsonl --agree $R/program_abstention_agree_$tag.jsonl \
      --support $R/program_abstention_support_$tag.jsonl --out $R/program_abstention_$tag.json > $LOGS/program_abstention_$tag.log 2>&1"
  }
  pabst qwen9b qwen3.5-9b $URL
  pabst gpt6luna gpt-6-luna $API
fi
exit 0
