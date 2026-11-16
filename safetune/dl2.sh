#!/bin/bash
source /etc/network_turbo >/dev/null 2>&1
export HF_HOME=/root/hf HF_HUB_DISABLE_XET=1
python - <<'PY'
from huggingface_hub import snapshot_download
for r in ["Qwen/Qwen2.5-1.5B-Instruct"]:
    try: print("OK", r, snapshot_download(r), flush=True)
    except Exception as e: print("FAIL", r, repr(e)[:300], flush=True)
PY
echo DL2DONE
