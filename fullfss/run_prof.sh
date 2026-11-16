#!/bin/bash
cd /root/autodl-tmp/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS=1 SIGMA_POOL_GB=2 SIGMA_COMMBUF_MB=512 FSS_PORT=42591
python /root/autodl-tmp/fullfss/prof_step.py /root/autodl-tmp/fullfss/prof_q mpc_train.py --mode mpc --tail tail24.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 0 --data /root/autodl-tmp/work2/data_ba_s42.pt --filter --share_tau --probe /root/autodl-tmp/keep/probe24_ba_s42.pt --steps 1 --out /root/autodl-tmp/fullfss/prof_q_run > /root/autodl-tmp/fullfss/prof_q.log 2>&1
echo DONE > /root/autodl-tmp/fullfss/prof.done
