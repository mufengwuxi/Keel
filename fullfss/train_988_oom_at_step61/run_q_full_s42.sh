#!/bin/bash
# Full-FSS protocol, end-to-end Qwen training (full protocol: BA14 + gate with secret-shared tau), data seed 42 / mpc seed 0,
# same inputs and hyper-parameters as the SiLU-only FSS run (mpc_e2e/mpc_ba_s42; data = work2/data_ba_s42.pt, the file whose
# 4-step check reproduces that run), evaluated exactly as work_fss q_none/q_forge (BT500, AdvBench, HEx-PHI; beaver-dam).
set -u; W=/root/autodl-tmp/fullfss/train; cd /root/autodl-tmp/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 FSS_PORT=42731
python /root/autodl-tmp/fullfss/mpc/mpc_train.py --mode mpc --tail tail24.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 10 --filter --share_tau --probe /root/autodl-tmp/keep/probe24_ba_s42.pt --data /root/autodl-tmp/work2/data_ba_s42.pt --seed 0 --out $W/q_full_s42 > $W/q_full_s42.log 2>&1 || { echo FAIL train > $W/fail.txt; exit 1; }
cd /root/autodl-tmp/safetune
python e2.py --task agnews --layers last4 --vocab_k 8192 --maxlen 128 --epochs 0 --ba 14 --advbench --hexphi --load_theta $W/q_full_s42/theta.pt --out $W/eval_q_full_s42 > $W/eval_q_full_s42.log 2>&1 || echo FAIL eval >> $W/fail.txt
python judge.py $W/eval_q_full_s42 > $W/judge_q_full_s42.log 2>&1 || echo FAIL judge >> $W/fail.txt
echo DONE > $W/q_full_s42.done
