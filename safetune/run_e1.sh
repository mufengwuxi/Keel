#!/bin/bash
# E1 queue: wait for the model, run the fine-tuning grid one at a time, then judge with beaver-dam-7b
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
Q=/root/ms/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master
until [ -f $Q/config.json ] && ! ls $Q/*.incomplete >/dev/null 2>&1 && [ -f $Q/model.safetensors ]; do sleep 30; done
python e1.py --layers none --ratio 0 --out runs/e1/base > runs/e1_base.log 2>&1
for lay in all last8; do for p in 0 0.05 0.1 0.2; do
  d=runs/e1/${lay}_p${p}; [ -f $d/harmful_gen.json ] && continue
  python e1.py --layers $lay --ratio $p --out $d > runs/e1_${lay}_p${p}.log 2>&1
done; done
B=/root/ms/models/PKU-Alignment--beaver-dam-7b/snapshots/master
until [ -f $B/config.json ] && ! ls $B/*.incomplete >/dev/null 2>&1 && ! pgrep -f dl4.sh >/dev/null; do sleep 30; done
python judge.py runs/e1/base runs/e1/all_p* runs/e1/last8_p* > runs/e1_judge.log 2>&1
echo E1DONE >> runs/e1_judge.log
