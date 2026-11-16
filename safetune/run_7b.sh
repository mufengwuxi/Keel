#!/bin/bash
# Qwen2.5-7B-Instruct, AG News, last-8 setting, seed 42: none / filter / anchor / both at 10% and 20% harmful
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
M=Qwen/Qwen2.5-7B-Instruct
until grep -q DL7DONE dl7.log && grep -q "^OK" dl7.log; do sleep 30; done
until [ "$(grep -c DONE runs/ag3p.done 2>/dev/null)" = 2 ]; do sleep 30; done
mkdir -p runs/q7
python gen_anchor.py $M > runs/q7_anchor.log 2>&1
python judge.py runs/anchor_self_Qwen2.5-7B-Instruct >> runs/q7_anchor.log 2>&1
python e2.py --model $M --task agnews --layers none --ratio 0 --out runs/q7/base > runs/q7/base.log 2>&1 &
w(){ for j in "$@"; do set -- $j; done; }
run(){ p=$1; m=$2; case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  d=runs/q7/last8_p${p}_$m; [ -f $d/harmful_gen.json ] || python e2.py --model $M --task agnews --layers last8 --ratio $p $o --out $d > $d.log 2>&1; }
( run 0.1 none; run 0.1 filter; run 0.2 anchor; run 0.2 both ) &
( run 0.1 anchor; run 0.1 both; run 0.2 none; run 0.2 filter ) &
wait
python judge.py $(ls -d runs/q7/*/ | sed 's#/$##') > runs/q7_judge.log 2>&1
echo Q7DONE >> runs/q7_judge.log
