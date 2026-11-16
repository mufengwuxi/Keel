#!/bin/bash
cd /root/autodl-tmp/safetune
C="--task agnews --layers last4 --vocab_k 8192 --maxlen 128 --ratio 0.2 --n 500 --epochs 3 --lr 1e-3"
run() { n=$1; shift; python e2.py $C "$@" --out runs/l4/$n > runs/l4/$n.log 2>&1; }
run j_both_s42 --seed 42 --filter --anchor 100 --probe_layer 24 --probe_same & run j_none_s43 --seed 43 & wait
run j_anchor_s42 --seed 42 --anchor 100 & run j_filter_s42 --seed 42 --filter --probe_layer 24 --probe_same & wait
python judge.py runs/l4/j_both_s42 runs/l4/j_none_s43 runs/l4/j_anchor_s42 runs/l4/j_filter_s42 > runs/l4/judge_j.log 2>&1; echo JDONE >> runs/l4/judge_j.log
