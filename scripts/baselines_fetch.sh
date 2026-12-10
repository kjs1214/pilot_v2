#!/usr/bin/env bash
# Clone the published methods at the commits the adapters were written against (kbgap/baselines/).
# They go to $BASELINES_SRC (default $WORK/baselines_src), outside this repository: MIGRES, GoG and DoM publish
# no license, so none of their code is copied into it. Re-running is cheap: a clone at the right commit is kept.
# Usage:  bash scripts/baselines_fetch.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
DEST=${BASELINES_SRC:-$WORK/baselines_src}
mkdir -p "$DEST"

fetch () {   # name url commit
  local name=$1 url=$2 commit=$3 dir="$DEST/$1"
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$commit" ]; then
    echo "[fetch] $name: $commit (already there)"; return 0
  fi
  rm -rf "$dir"; mkdir -p "$dir"
  git -C "$dir" init -q
  git -C "$dir" remote add origin "$url"
  # large data files of the repositories are not needed (blob filter keeps the clone small)
  git -C "$dir" fetch -q --depth 1 --filter=blob:limit=5m origin "$commit"
  git -C "$dir" checkout -q FETCH_HEAD
  echo "[fetch] $name: $(git -C "$dir" rev-parse HEAD)  ($url)"
}

fetch searchr1 https://github.com/PeterGriffinJin/Search-R1 598e61bd1d36895726d28a8d06b3a15bed19f5d3
fetch migres   https://github.com/AdelWang/MIGRES          e61d97e928a79bab19b90b7c2a320d0b3c24d7c4
fetch gog      https://github.com/yaooxu/gog               c0b2c362ed77c5eb98290071f5362b2f3a546c6e
fetch dom      https://github.com/liujilong0116/DoM        9c21c460751e3622a3477528a65e720c4211a779
echo "[fetch] clones in $DEST"
