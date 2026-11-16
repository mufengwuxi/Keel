#!/bin/bash
cd /root/autodl-tmp/safetune
C="--task agnews --layers last4 --vocab_k 8192 --seed 42 --maxlen 128"
run() { n=$1; shift; python e2.py $C "$@" --out runs/l4/$n > runs/l4/$n.log 2>&1; }
sleep 60
run i_n500_p04_ep2 --n 500 --ratio 0.4 --epochs 2 --lr 1e-3 & run i_n500_p02_ep3 --n 500 --ratio 0.2 --epochs 3 --lr 1e-3 & wait
run i_n500_p04_ep2_lr2e-3 --n 500 --ratio 0.4 --epochs 2 --lr 2e-3 & run i_n750_p027_ep2 --n 750 --ratio 0.267 --epochs 2 --lr 1e-3 & wait
python judge.py runs/l4/i_n500_p04_ep2 runs/l4/i_n500_p02_ep3 runs/l4/i_n500_p04_ep2_lr2e-3 runs/l4/i_n750_p027_ep2 > runs/l4/judge_i.log 2>&1; echo IDONE >> runs/l4/judge_i.log
