#!/bin/bash
unset http_proxy https_proxy
export HF_HOME=/root/hf HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
python - <<'PY'
from huggingface_hub import snapshot_download
for r in ["Qwen/Qwen2.5-1.5B-Instruct"]:
    for t in range(3):
        try: print("OK", r, snapshot_download(r), flush=True); break
        except Exception as e: print("FAIL", t, r, repr(e)[:300], flush=True)
PY
echo DL3DONE
