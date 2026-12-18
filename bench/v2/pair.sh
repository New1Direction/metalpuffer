#!/usr/bin/env bash
# An interleaved comparison on the Phase 1 configuration: for each seed, one run of the base row, then one run of
# the option row with the extra flags. Interleaving puts both rows through the same minutes of the machine.
#
#   bench/v2/pair.sh BASE_ROW OPTION_ROW FIRST_SEED LAST_SEED [--save] -- <option's extra flags>
#
# Then: python3 bench/v2/ablate.py compare --base BASE_ROW --option OPTION_ROW --metric sps
set -euo pipefail
if [ "$#" -lt 5 ]; then
  sed -n '2,7p' "$0" >&2
  exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
base_row="$1"; option_row="$2"; first="$3"; last="$4"; shift 4
save=()
if [ "$1" = "--save" ]; then save=(--save); shift; fi
if [ "${1:-}" != "--" ]; then
  echo "pair.sh: expected -- before the option's extra flags" >&2
  exit 2
fi
shift
phase1=(--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643
        --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1)
for seed in $(seq "$first" "$last"); do
  python3 "$here/ablate.py" run --row "$base_row" --seeds "$seed" "${save[@]}" -- "${phase1[@]}"
  python3 "$here/ablate.py" run --row "$option_row" --seeds "$seed" "${save[@]}" -- "${phase1[@]}" "$@"
done
