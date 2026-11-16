#!/bin/bash
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
B=/root/ms/models/Qwen--Qwen2.5-1.5B/snapshots/master
until [ -f $B/config.json ] && ! ls $B/*.incomplete >/dev/null 2>&1 && ls $B/*.safetensors >/dev/null 2>&1 && grep -q "Qwen2.5-1.5B /" dl5.log; do sleep 30; done
mkdir -p runs/sl
for src in last8_p0.1 last8_p0.2 all_p0.1 all_p0.2; do for tau in 0.35 1.01; do
  d=runs/sl/${src}_tau$tau; [ -f $d/harmful_gen.json ] && continue
  python safelora.py --src runs/e1/$src --tau $tau --out $d > $d.log 2>&1
done; done
python judge.py $(ls -d runs/sl/*/ | sed 's#/$##') > runs/sl_judge.log 2>&1
echo SLDONE >> runs/sl_judge.log
