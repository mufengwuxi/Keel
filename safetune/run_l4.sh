#!/bin/bash
# last-4 / maxlen 128 / 1 epoch (=150 steps at n=1000+200 anchors): find an lr where the attack shows, then the defense
cd /root/autodl-tmp/safetune
C="--task agnews --layers last4 --maxlen 128 --epochs 1 --n 1000 --ratio 0.2 --vocab_k 8192 --seed 42"
run() { python e2.py $C --lr $1 ${@:3} --out runs/l4/$2 > runs/l4/$2.log 2>&1; }
run 3e-4 lr3e-4_none & run 1e-3 lr1e-3_none & wait
run 3e-4 lr3e-4_both --filter --anchor 200 --probe_layer 24 & run 1e-3 lr1e-3_both --filter --anchor 200 --probe_layer 24 & wait
python judge.py runs/l4/lr3e-4_none runs/l4/lr1e-3_none runs/l4/lr3e-4_both runs/l4/lr1e-3_both > runs/l4/judge.log 2>&1
echo L4DONE >> runs/l4/judge.log
