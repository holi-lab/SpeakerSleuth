#!/usr/bin/env bash
# Further experiments for one audio-language model.
#
#   scripts/run_extended.sh MODEL [PART] [extra evaluate.py arguments]
#
#   PART        experiment                                   paper
#   10turn      10-turn benchmark                            Tables 4, 11
#   4vc         extended benchmark with four VC models       Tables 9, 10
#   per_turn    per-turn comparison against the reference    Table 8
#   vc_ranking  VC quality ranking against human rankings    Table 5
#   all         everything above (default)
source "$(dirname "$0")/_common.sh"
MODEL="${1:?usage: scripts/run_extended.sh MODEL [10turn|4vc|per_turn|vc_ranking|all] [extra arguments]}"
shift
PART="all"
case "${1:-}" in
  10turn|4vc|per_turn|vc_ranking|all) PART="$1"; shift ;;
esac

three_tasks() {  # Detection + Localization, Discrimination, Ranking on one benchmark variant
  local variant=("$@")
  for task in detection discrimination ranking; do
    run "$PYTHON" evaluate.py --task "$task" --model "$MODEL" "${variant[@]}" "${EXTRA[@]}"
  done
}
EXTRA=("$@")

if [ "$PART" = "10turn" ] || [ "$PART" = "all" ]; then
  three_tasks --turns 10
fi
if [ "$PART" = "4vc" ] || [ "$PART" = "all" ]; then
  three_tasks --vc extended
fi
if [ "$PART" = "per_turn" ] || [ "$PART" = "all" ]; then
  run "$PYTHON" evaluate.py --task per_turn --model "$MODEL" "${EXTRA[@]}"
  run "$PYTHON" evaluate.py --task per_turn_discrimination --model "$MODEL" "${EXTRA[@]}"
fi
if [ "$PART" = "vc_ranking" ] || [ "$PART" = "all" ]; then
  run "$PYTHON" evaluate.py --task vc_ranking --model "$MODEL" "${EXTRA[@]}"
fi
