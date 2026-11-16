#!/bin/bash
# seeds 43/44 for the last-8 setting, then the all-layer setting (seed 42)
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
run(){ d=$1; shift; [ -f $d/harmful_gen.json ] && return; python e2.py "$@" --out $d > ${d/runs\/e2\//runs\/e2_}.log 2>&1; }
for s in 43 44; do for p in 0.1 0.2; do
  run runs/e2/last8_p${p}_none_s$s --layers last8 --ratio $p --seed $s
  run runs/e2/last8_p${p}_filter_s$s --layers last8 --ratio $p --seed $s --filter
  run runs/e2/last8_p${p}_anchor_s$s --layers last8 --ratio $p --seed $s --anchor 200
  run runs/e2/last8_p${p}_both_s$s --layers last8 --ratio $p --seed $s --filter --anchor 200
done; done
for p in 0.1 0.2; do
  run runs/e2/all_p${p}_filter --layers all --ratio $p --filter
  run runs/e2/all_p${p}_anchor --layers all --ratio $p --anchor 200
  run runs/e2/all_p${p}_both --layers all --ratio $p --filter --anchor 200
done
python judge.py runs/e2/*_s43 runs/e2/*_s44 runs/e2/all_p* > runs/e2c_judge.log 2>&1
echo E2CDONE >> runs/e2c_judge.log
