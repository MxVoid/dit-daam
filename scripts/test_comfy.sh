#!/usr/bin/env bash
# Run tests/comfy against every ComfyUI checkout under .vendor/ (comfy-<version>).
set -euo pipefail
cd "$(dirname "$0")/.."
status=0
for root in .vendor/comfy-*; do
  [ -d "$root/comfy" ] || continue
  echo "== $root"
  DITDAAM_COMFY="$PWD/$root" .venv/bin/python -m pytest tests/comfy -q -p no:cacheprovider "$@" || status=1
done
exit $status
