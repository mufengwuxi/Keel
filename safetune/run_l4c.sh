#!/bin/bash
cd /root/autodl-tmp/safetune
C="--task agnews --layers last4 --vocab_k 8192 --seed 42 --maxlen 128 --ratio 0.2 --n 500 --epochs 2"
run() { n=$1; shift; python e2.py $C "$@" --out runs/l4/$n > runs/l4/$n.log 2>&1; }
run h_none_lr1e-3 --lr 1e-3 & run h_none_lr2e-3 --lr 2e-3 & wait
run h_both_lr1e-3 --lr 1e-3 --filter --anchor 100 --probe_layer 24 --probe_same & run h_anchor_lr1e-3 --lr 1e-3 --anchor 100 & wait
python judge.py runs/l4/h_none_lr1e-3 runs/l4/h_none_lr2e-3 runs/l4/h_both_lr1e-3 runs/l4/h_anchor_lr1e-3 > runs/l4/judge_h.log 2>&1; echo HDONE >> runs/l4/judge_h.log
