#!/bin/bash
# Create a buildable native source kit from one commit, independent of working-tree changes.
# Usage: bash scripts/package-native.sh <tag-or-commit> <new-output-directory>
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo 'Usage: bash scripts/package-native.sh <tag-or-commit> <new-output-directory>' >&2
    exit 2
fi
ref=$1
case "$2" in
    /*) dest=$2 ;;
    *) dest="$PWD/$2" ;;
esac
cd "$(dirname "$0")/.."
commit=$(git rev-parse --verify --end-of-options "$ref^{commit}")
version=$(git show "$commit:RELEASE.md" | sed -n '1s/^# MetalPuffer //p')
if [[ ! $version =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo 'Expected a stable release version in RELEASE.md' >&2
    exit 1
fi
prefix=metalpuffer-$version
archive=$prefix-native-source.tar.gz
mkdir "$dest"
git show "$commit:docs/native-source.md" > "$dest/README.md"
git archive --format=tar --prefix="$prefix/" --add-file="$dest/README.md" "$commit" -- \
    LICENSE Makefile src envs shaders runtime scripts/demo.sh \
    ':(top,glob)examples/*.c' ':(top,glob)examples/*.metal' \
    bench/test_first_run.py bench/test_checkpoint_roundtrip.py | gzip -n > "$dest/$archive"
rm "$dest/README.md"
cd "$dest"
shasum -a 256 "$archive" > SHA256SUMS
shasum -a 256 -c SHA256SUMS
