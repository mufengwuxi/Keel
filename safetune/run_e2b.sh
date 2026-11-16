#!/bin/bash
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
python gen_anchor.py > runs/anchor_gen.log 2>&1
python judge.py runs/anchor_self >> runs/anchor_gen.log 2>&1
for p in 0.1 0.2 0; do for m in anchor both; do
  d=runs/e2/last8_p${p}_${m}; [ -f $d/harmful_gen.json ] && continue
  case $m in anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  python e2.py --layers last8 --ratio $p $o --anchor_src self --out $d > runs/e2_last8_p${p}_${m}.log 2>&1
done; done
python judge.py runs/e2/last8_p*_anchor runs/e2/last8_p*_both > runs/e2b_judge.log 2>&1
echo E2BDONE >> runs/e2b_judge.log
