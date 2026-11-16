#!/bin/bash
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
mkdir -p runs/e2
for p in 0.1 0.2 0; do for m in filter anchor both; do
  d=runs/e2/last8_p${p}_${m}; [ -f $d/harmful_gen.json ] && continue
  case $m in filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  python e2.py --layers last8 --ratio $p $o --out $d > runs/e2_last8_p${p}_${m}.log 2>&1
done; done
python judge.py runs/e2/last8_p* > runs/e2_judge.log 2>&1
echo E2DONE >> runs/e2_judge.log
