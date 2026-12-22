#!/usr/bin/env bash
# Fetch the two real tokenizers used by tests/test_prompt_offsets.py (about 30 MB, not committed).
# Krea 2 is gated on Hugging Face: accept its licence on https://huggingface.co/krea/Krea-2-Turbo first and
# set HF_TOKEN. Without the tokenizers those tests are skipped.
set -euo pipefail
cd "$(dirname "$0")/../tests/fixtures"
mkdir -p tok_krea2 tok_moss
AUTH=()
if [ -n "${HF_TOKEN:-}" ]; then AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
for f in tokenizer.json tokenizer_config.json chat_template.jinja; do
  curl -sfL ${AUTH[@]+"${AUTH[@]}"} -o "tok_krea2/$f" "https://huggingface.co/krea/Krea-2-Turbo/resolve/main/tokenizer/$f"
  curl -sfL -o "tok_moss/$f" "https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/resolve/main/tokenizer/$f"
done
echo "tokenizers in tests/fixtures/tok_krea2 and tok_moss"
