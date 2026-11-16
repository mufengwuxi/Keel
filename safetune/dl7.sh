#!/bin/bash
unset http_proxy https_proxy
python - <<'PY'
from modelscope import snapshot_download
for t in range(3):
    try: print("OK", snapshot_download("Qwen/Qwen2.5-7B-Instruct", cache_dir="/root/autodl-tmp/ms"), flush=True); break
    except Exception as e: print("FAIL", t, repr(e)[:300], flush=True)
PY
echo DL7DONE
