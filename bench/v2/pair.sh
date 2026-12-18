#!/usr/bin/env bash
# An interleaved comparison on the Phase 1 configuration: for each seed, one run of the base row, then one run of
# the option row. Interleaving puts both rows through the same minutes of the machine.
#
#   bench/v2/pair.sh BASE_ROW OPTION_ROW FIRST_SEED LAST_SEED [--save] -- <option's extra flags>
#   bench/v2/pair.sh BASE_ROW OPTION_ROW FIRST_SEED LAST_SEED [--save] -- <base's extra flags> -- <option's extra flags>
#
# Then: python3 bench/v2/ablate.py compare --base BASE_ROW --option OPTION_ROW --metric sps
set -euo pipefail
usage() {
  sed -n '2,8p' "$0" >&2
  exit 2
}
[ "$#" -ge 5 ] || usage
here="$(cd "$(dirname "$0")" && pwd)"
base_row="$1"; option_row="$2"; first="$3"; last="$4"; shift 4
save=()
if [ "$1" = "--save" ]; then save=(--save); shift; fi
[ "${1:-}" = "--" ] || usage
shift
# One group of flags is the option's. Two groups, separated by --, are the base's and then the option's.
group_one=(); group_two=(); groups=1
for arg in "$@"; do
  if [ "$arg" = "--" ]; then
    [ "$groups" -eq 1 ] || usage
    groups=2
  elif [ "$groups" -eq 1 ]; then
    group_one+=("$arg")
  else
    group_two+=("$arg")
  fi
done
if [ "$groups" -eq 1 ]; then base_flags=(); option_flags=("${group_one[@]}"); else
  base_flags=("${group_one[@]}"); option_flags=("${group_two[@]}")
fi
phase1=(--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643
        --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1)
for seed in $(seq "$first" "$last"); do
  python3 "$here/ablate.py" run --row "$base_row" --seeds "$seed" ${save[@]+"${save[@]}"} -- \
    "${phase1[@]}" ${base_flags[@]+"${base_flags[@]}"}
  python3 "$here/ablate.py" run --row "$option_row" --seeds "$seed" ${save[@]+"${save[@]}"} -- \
    "${phase1[@]}" ${option_flags[@]+"${option_flags[@]}"}
done
