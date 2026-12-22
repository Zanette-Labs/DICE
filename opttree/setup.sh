#!/usr/bin/env bash
# Clone OPT-Tree at the pinned commit, apply patches/opttree.patch, add the DICE files, download the Spec-Bench questions.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPTTREE_URL=${OPTTREE_URL:-https://github.com/jikai0Wang/OPT-Tree.git}
OPTTREE_COMMIT=8102cb247990811298e3fe40b8dc21509b811fe6
SPECBENCH_COMMIT=fd2c1cd7d2201ef71db4c5f4e455008f017967bf
DEST=${1:-$HERE/OPT-Tree}

git clone "$OPTTREE_URL" "$DEST"
git -C "$DEST" checkout -q "$OPTTREE_COMMIT"
git -C "$DEST" apply "$HERE/patches/opttree.patch"
cp "$HERE/dice/opt_dice.py" "$HERE/dice/gumbel_hash.py" "$DEST/opt_classic/"

if [ ! -f "$HERE/data/spec_bench.jsonl" ]; then
  curl -fsSL -o "$HERE/data/spec_bench.jsonl" \
    "https://raw.githubusercontent.com/hemingkx/Spec-Bench/$SPECBENCH_COMMIT/data/spec_bench/question.jsonl"
fi
echo "OPT-Tree ready in $DEST"
