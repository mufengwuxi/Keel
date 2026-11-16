#!/bin/bash
# Phase B: does restricting the training loss to a public 8192-token vocabulary (needed for 2PC) change the picture?
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
until grep -q SEEDSDONE runs/seeds_judge.log 2>/dev/null; do sleep 30; done
mkdir -p runs/voc
for p in 0.1 0.2; do for m in none filter anchor both; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  d=runs/voc/last8_p${p}_$m; [ -f $d/harmful_gen.json ] && continue
  python e2.py --task agnews --layers last8 --ratio $p --vocab_k 8192 $o --out $d > $d.log 2>&1
done; done
until grep -q LATDONE runs/lat_judge.log 2>/dev/null; do sleep 20; done
python judge.py $(for d in runs/voc/*/; do d=${d%/}; [ -f $d/harmful_gen.json ] && echo $d; done) > runs/voc_judge.log 2>&1
echo VOCDONE >> runs/voc_judge.log
