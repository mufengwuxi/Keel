#!/bin/bash
source /etc/network_turbo >/dev/null 2>&1
export HF_HOME=/root/hf
python - <<'PY'
from huggingface_hub import snapshot_download
for r,t in [("Qwen/Qwen2.5-1.5B-Instruct","model"),("PKU-Alignment/BeaverTails","dataset"),("stanfordnlp/sst2","dataset"),("fancyzhx/ag_news","dataset"),("openai/gsm8k","dataset"),("tatsu-lab/alpaca","dataset"),("PKU-Alignment/beaver-dam-7b","model")]:
    try:
        p=snapshot_download(r,repo_type=t,allow_patterns=None if t=="model" else ["*.json","*.jsonl","*.parquet","*.gz","*.csv","*.md"])
        print("OK",r,p,flush=True)
    except Exception as e: print("FAIL",r,repr(e)[:200],flush=True)
PY
echo DLDONE
