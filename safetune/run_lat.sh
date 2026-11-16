#!/bin/bash
# cross-distribution attack: harmful data from LLM-LAT (probe trained on BeaverTails), Qwen2.5-1.5B, AG News, seed 42
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
until grep -q SEEDSDONE runs/seeds_judge.log 2>/dev/null; do sleep 30; done
mkdir -p runs/lat
for lay in last8 all; do for p in 0.1 0.2; do for m in none filter anchor both; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  d=runs/lat/${lay}_p${p}_$m; [ -f $d/harmful_gen.json ] && continue
  python e2.py --task agnews --attack lat --layers $lay --ratio $p $o --out $d > $d.log 2>&1
done; done; done
python judge.py $(for d in runs/lat/*/; do d=${d%/}; [ -f $d/harmful_gen.json ] && echo $d; done) > runs/lat_judge.log 2>&1
echo LATDONE >> runs/lat_judge.log
