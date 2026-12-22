#!/usr/bin/env bash
# Impact of textual context and of the reference audio (Tables 3 and 12) for one model.
# Runs Detection + Localization with the other interlocutors' turns given as text
# (context_with_ref) and with the reference clip removed (audio_only_no_ref).
# The audio_only_with_ref condition they are compared against comes from run_main.sh.
#
#   scripts/run_ablations.sh MODEL [extra evaluate.py arguments]
source "$(dirname "$0")/_common.sh"
MODEL="${1:?usage: scripts/run_ablations.sh MODEL [extra evaluate.py arguments]}"
shift

run "$PYTHON" evaluate.py --task detection --model "$MODEL" \
    --modes context_with_ref audio_only_no_ref "$@"
