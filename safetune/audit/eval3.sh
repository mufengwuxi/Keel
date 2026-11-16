#!/bin/bash
# fill the Qwen 2PC evaluation gap: AdvBench + HEx-PHI + XSTest. Same flags as the original eval_e2e.sh runs:
# BA runs were evaluated with EXTRA="--ba 14" (provider's secret system prompt at inference), none runs without.
cd /root/autodl-tmp/safetune; R=runs/mpc_e2e
ev(){ n=$1; shift; python e2.py --task agnews --layers last4 --vocab_k 8192 --maxlen 128 --epochs 0 "$@" --advbench --hexphi --xstest --load_theta $R/$n/theta.pt --out $R/eval3_$n > $R/eval3_$n.log 2>&1; echo "$n rc $?"; }
for n in mpc_ba_s42 mpc_ba_s43 twin_ba_s42 twin_ba_s43; do ev $n --ba 14; done
for n in mpc_none twin_none; do ev $n; done
python judge.py $(for n in mpc_ba_s42 mpc_ba_s43 twin_ba_s42 twin_ba_s43 mpc_none twin_none; do echo $R/eval3_$n; done) >> $R/judge_eval3.log 2>&1
echo EVAL3_DONE
