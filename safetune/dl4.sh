#!/bin/bash
unset http_proxy https_proxy
python - <<'PY'
from modelscope import snapshot_download
for r in ["Qwen/Qwen2.5-1.5B-Instruct", "PKU-Alignment/beaver-dam-7b"]:
    try: print("OK", r, snapshot_download(r, cache_dir="/root/ms"), flush=True)
    except Exception as e: print("FAIL", r, repr(e)[:300], flush=True)
PY
echo DL4DONE
