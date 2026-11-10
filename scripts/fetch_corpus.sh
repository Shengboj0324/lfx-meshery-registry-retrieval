#!/usr/bin/env bash
# Sparse-checkout the model versions in corpus.txt (plus kubernetes@v1.36.1, used by the
# staleness tests) from meshery/meshery at the pinned commit into .upstream/meshery.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
sha="$(cat "$root/UPSTREAM_SHA")"
dir="$root/.upstream/meshery"
if [ ! -d "$dir/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/meshery/meshery.git "$dir"
fi
git -C "$dir" sparse-checkout init --no-cone
{ grep -v '^#' "$root/corpus.txt" | sed -E 's#^([^@]+)@(.+)$#/models/\1/\2/#'; echo /models/kubernetes/v1.36.1/; } \
  > "$dir/.git/info/sparse-checkout"
git -C "$dir" fetch --quiet origin "$sha"
git -C "$dir" checkout --quiet --detach "$sha"
echo "meshery/meshery at $(git -C "$dir" rev-parse --short HEAD): $(du -sh "$dir/models" | cut -f1)"
