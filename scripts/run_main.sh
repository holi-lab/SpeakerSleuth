#!/usr/bin/env bash
# Main results (Table 2) for one audio-language model on the primary benchmark
# (5-turn, FreeVC): Detection + Localization, Discrimination (classification and ranking).
#
#   scripts/run_main.sh MODEL [extra evaluate.py arguments]
#   scripts/run_main.sh qwen2.5-omni-7b --batch_size 4
#   DRY_RUN=1 scripts/run_main.sh openrouter-gemini-2.5-pro
source "$(dirname "$0")/_common.sh"
MODEL="${1:?usage: scripts/run_main.sh MODEL [extra evaluate.py arguments]}"
shift

# Detection + Localization: audio-only input with a reference clip
run "$PYTHON" evaluate.py --task detection --model "$MODEL" "$@"
# Discrimination: audio-only input, no reference clip
run "$PYTHON" evaluate.py --task discrimination --model "$MODEL" "$@"
run "$PYTHON" evaluate.py --task ranking --model "$MODEL" "$@"
