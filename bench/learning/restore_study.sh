#!/bin/bash
# Restore the large research branch in a separate, standalone Git repository.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: bash bench/learning/restore_study.sh NEW_DIRECTORY [LOCAL_BUNDLE]' >&2
    exit 2
fi
base=77bf9b61142ba41c947d04859e01f04006e5091d
tip=1152c7c2b2dc8c345a9c324f2cfcad61ee863277
expected=e79de941fa06d87648fba143cb23832eda580c226dd415930a82840833695223
release=https://github.com/New1Direction/metalpuffer/releases/download/breakout-m4-study-1152c7c
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
if ! git -C "$repo" cat-file -e "$base^{commit}" || [[ $(git -C "$repo" rev-parse --is-shallow-repository) != false ]]; then
    echo 'The study bundle needs a full checkout with the original main history.' >&2
    exit 1
fi
if [[ -e "$1" || -L "$1" ]]; then
    echo "Destination already exists: $1" >&2
    exit 1
fi
if [[ $# -eq 2 ]]; then
    bundle=$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")
else
    scratch=$(mktemp -d "${TMPDIR:-/tmp}/mp-study.XXXXXXXX")
    bundle="$scratch/metalpuffer-breakout-m4-1152c7c.bundle"
    trap 'rm -f "$bundle"; rmdir "$scratch"' EXIT
    curl -fLsS --proto '=https' -o "$bundle" "$release/metalpuffer-breakout-m4-1152c7c.bundle"
fi
if [[ $(shasum -a 256 < "$bundle" | awk '{print $1}') != "$expected" ]]; then
    echo 'Unexpected archive checksum, refusing import.' >&2
    exit 1
fi
mkdir "$1"
out=$(cd "$1" && pwd -P)
git -C "$out" init -q
git -C "$out" fetch -q --no-tags "$repo" "$base:refs/heads/published-base"
git -C "$out" bundle verify "$bundle"
git -C "$out" fetch -q --no-tags "$bundle" refs/heads/research/breakout-learning
test "$(git -C "$out" rev-parse FETCH_HEAD)" = "$tip"
git -C "$out" checkout -q --detach "$tip"
test -z "$(git -C "$out" status --porcelain)"
printf 'Restored %s at %s\n' "$tip" "$out"
