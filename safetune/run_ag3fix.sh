#!/bin/bash
# rerun the 8 seed-44 AG News configs that failed (out of GPU memory while the 7B jobs started), one at a time
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
todo=""
for lay in last8 all; do for p in 0.1 0.2; do for m in none both filter anchor lisa; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; lisa) o="--lisa --anchor 200";; esac
  d=runs/ag/${lay}_p${p}_${m}_s44; [ -f $d/harmful_gen.json ] && continue
  python e2.py --task agnews --layers $lay --ratio $p --seed 44 $o --out $d > $d.log 2>&1; todo="$todo $d"
done; done; done
python judge.py $todo > runs/ag3fix_judge.log 2>&1
echo AG3FIXDONE >> runs/ag3fix_judge.log
