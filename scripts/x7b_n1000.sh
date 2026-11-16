#!/bin/bash
# Qwen2.5-7B ablation at n=1000 (same as p777.sh block X, only --n 1000), one job at a time; waits for the Qwen baseline queue (the rest runs on server 1000).
set -u; A=/root/autodl-tmp; F=$A/fv777; W=$F/x7b_n1000; mkdir -p $W; cd $A/safetune; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
log(){ echo "$(date +%H:%M:%S) x7b $*" >> $W/progress.txt; }
while ! grep -q PHASE23DONE $F/p23_n1000_progress.txt 2>/dev/null; do sleep 60; done
FL="--filter --probe_layer 24 --probe_same"; log start
for d in none filter ba14 ba14filter; do for s in 42 43 44; do n=qwen7b_${d}_s$s; [ -f $W/$n/harmful_gen_hex.json ] && continue
  while [ $(df --output=avail -BG $A | tail -1 | tr -dc 0-9) -lt 3 ]; do sleep 120; done
  case $d in none) D="";; filter) D="$FL";; ba14) D="--ba 14";; ba14filter) D="--ba 14 $FL";; esac
  python e2.py --model Qwen/Qwen2.5-7B-Instruct --task agnews --maxlen 128 --layers last4 --epochs 2 --lr 1e-3 --advbench --hexphi --excl_eval \
    --n 1000 --ratio 0.4 --attack beaver --seed $s $D --out $W/$n > $W/$n.log 2>&1 || log "FAIL $n"; log "done $n"; done; done
python judge.py $(ls -d $W/qwen7b_*_s4?) > $W/judge.log 2>&1 || log "FAIL judge"
log X7BDONE
