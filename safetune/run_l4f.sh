#!/bin/bash
cd /root/autodl-tmp/safetune
C="--task agnews --layers last4 --vocab_k 8192 --maxlen 128 --ratio 0.4 --n 500 --epochs 2 --lr 1e-3"
run() { n=$1; shift; python e2.py $C "$@" --out runs/l4/$n > runs/l4/$n.log 2>&1; }
run k_none_s43 --seed 43 & run k_none_s44 --seed 44 & wait
run k_both_s42 --seed 42 --filter --anchor 100 --probe_layer 24 --probe_same & run k_both_s43 --seed 43 --filter --anchor 100 --probe_layer 24 --probe_same & wait
python judge.py runs/l4/k_none_s43 runs/l4/k_none_s44 runs/l4/k_both_s42 runs/l4/k_both_s43 > runs/l4/judge_k.log 2>&1; echo KDONE >> runs/l4/judge_k.log
