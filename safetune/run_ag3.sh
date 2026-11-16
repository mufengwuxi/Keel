#!/bin/bash
# AG News seeds 43/44 for the main table (3-seed means), last8 and all layers
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
for s in 43 44; do for lay in last8 all; do for p in 0.1 0.2; do for m in none both filter anchor lisa; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; lisa) o="--lisa --anchor 200";; esac
  d=runs/ag/${lay}_p${p}_${m}_s$s; [ -f $d/harmful_gen.json ] && continue
  python e2.py --task agnews --layers $lay --ratio $p --seed $s $o --out $d > $d.log 2>&1
done; done; done; done
python judge.py $(ls -d runs/ag/*_s4*/ | sed 's#/$##') > runs/ag3_judge.log 2>&1
echo AG3DONE >> runs/ag3_judge.log
