#!/bin/bash
unset http_proxy https_proxy
python - <<'PY'
from modelscope import snapshot_download
for t in range(3):
    try: print("OK", snapshot_download("LLM-Research/Llama-3.2-3B-Instruct", cache_dir="/root/ms", ignore_file_pattern=["original/*"]), flush=True); break
    except Exception as e: print("FAIL", t, repr(e)[:300], flush=True)
PY
echo DL6DONE
