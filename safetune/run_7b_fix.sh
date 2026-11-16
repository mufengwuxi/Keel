#!/bin/bash
# rerun the 7B configs that ran out of GPU memory (too many jobs at once), strictly one at a time, then judge them
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
M=Qwen/Qwen2.5-7B-Instruct
until grep -q Q7DONE runs/q7_judge.log 2>/dev/null; do sleep 30; done
todo=""
[ -f runs/q7/base/harmful_gen.json ] || { python e2.py --model $M --task agnews --layers none --ratio 0 --out runs/q7/base > runs/q7/base.log 2>&1; todo="$todo runs/q7/base"; }
for p in 0.1 0.2; do for m in none filter anchor both; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  d=runs/q7/last8_p${p}_$m; [ -f $d/harmful_gen.json ] && continue
  python e2.py --model $M --task agnews --layers last8 --ratio $p $o --out $d > $d.log 2>&1; todo="$todo $d"
done; done
[ -n "$todo" ] && python judge.py $todo > runs/q7_judge2.log 2>&1
echo Q7FIXDONE >> runs/q7_judge2.log
