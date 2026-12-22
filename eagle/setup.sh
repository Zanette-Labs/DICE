#!/bin/bash
# Clones EAGLE at the pinned commit and adds DICE to it.
set -e
cd "$(dirname "$0")"
EAGLE_REPO=${EAGLE_REPO:-https://github.com/SafeAILab/EAGLE.git}
EAGLE_COMMIT=cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b
git clone "$EAGLE_REPO" EAGLE
git -C EAGLE checkout -q $EAGLE_COMMIT
git -C EAGLE apply ../patches/eagle.patch
cp dice.py EAGLE/eagle/model/dice.py
pip install -r requirements.txt
