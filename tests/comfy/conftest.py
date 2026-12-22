"""Tests in this folder run the real ComfyUI code. Point DITDAAM_COMFY at a ComfyUI checkout
(scripts/test_comfy.sh does it for every checkout under .vendor/). Without it the folder is skipped."""

import os
import sys

ROOT = os.environ.get("DITDAAM_COMFY")
collect_ignore_glob = [] if ROOT else ["test_*.py"]
if ROOT:
    sys.path.insert(0, ROOT)
