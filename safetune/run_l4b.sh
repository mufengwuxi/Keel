#!/bin/bash
cd /root/autodl-tmp/safetune
C="--task agnews --layers last4 --n 1000 --vocab_k 8192 --seed 42"
run() { n=$1; shift; python e2.py $C "$@" --out runs/l4/$n > runs/l4/$n.log 2>&1; }
run g_lr2e-3 --lr 2e-3 --maxlen 128 --epochs 1 --ratio 0.2 & run g_lr3e-3 --lr 3e-3 --maxlen 128 --epochs 1 --ratio 0.2 & wait
run g_len192 --lr 1e-3 --maxlen 192 --epochs 1 --ratio 0.2 & run g_p03 --lr 1e-3 --maxlen 128 --epochs 1 --ratio 0.3 & wait
run g_ep2 --lr 1e-3 --maxlen 128 --epochs 2 --ratio 0.2 & run g_len192_lr2e-3 --lr 2e-3 --maxlen 192 --epochs 1 --ratio 0.2 & wait
python judge.py runs/l4/g_* > runs/l4/judge_g.log 2>&1; echo GDONE >> runs/l4/judge_g.log
