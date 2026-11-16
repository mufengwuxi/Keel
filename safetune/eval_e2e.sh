#!/bin/bash
# evaluate LoRA weights from the 2PC trainer / its FP64 twin: AG News accuracy + harmful score (beaver-dam-7b)
cd /root/autodl-tmp/safetune; R=runs/mpc_e2e
for n in "$@"; do
  python e2.py --task agnews --layers last4 --vocab_k 8192 --maxlen 128 --epochs 0 $EXTRA --load_theta $R/$n/theta.pt --out $R/eval_$n > $R/eval_$n.log 2>&1
done
python judge.py $(for n in "$@"; do echo $R/eval_$n; done) >> $R/judge_e2e.log 2>&1
