#!/usr/bin/env bash
# Clone pinned upstream benchmark repositories into gitignored vendor/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p vendor

clone_pinned() {
  local name="$1"
  local url="$2"
  local rev="$3"
  local dest="vendor/$name"
  if [ -d "$dest/.git" ]; then
    echo "[skip] $dest already exists ($(git -C "$dest" rev-parse --short HEAD))"
    return 0
  fi
  echo "[clone] $name @ $rev"
  git clone --no-checkout "$url" "$dest"
  git -C "$dest" fetch --depth 1 origin "$rev" 2>/dev/null || git -C "$dest" fetch origin
  git -C "$dest" checkout "$rev"
}

clone_pinned "HarmBench"      "https://github.com/centerforaisafety/HarmBench.git"   "8e1604d"
clone_pinned "JailbreakBench" "https://github.com/JailbreakBench/jailbreakbench.git" "23dbdf6"
clone_pinned "Meta_SecAlign"  "https://github.com/facebookresearch/Meta_SecAlign.git" "2031502"
clone_pinned "xstest"         "https://github.com/paul-rottger/xstest.git"           "d7bb5bd"

echo "[ok] Vendor benchmark repositories ready under $ROOT/vendor"
