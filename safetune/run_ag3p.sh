#!/bin/bash
# resume AG News seeds 43/44 after the server move; worker $1 of 2 takes every other remaining job
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
k=0
for s in 43 44; do for lay in last8 all; do for p in 0.1 0.2; do for m in none both filter anchor lisa; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; lisa) o="--lisa --anchor 200";; esac
  d=runs/ag/${lay}_p${p}_${m}_s$s; [ -f $d/harmful_gen.json ] && continue
  k=$((k+1)); [ $((k % 2)) -ne $1 ] && continue
  python e2.py --task agnews --layers $lay --ratio $p --seed $s $o --out $d > $d.log 2>&1
done; done; done; done
echo "W$1DONE" >> runs/ag3p.done
