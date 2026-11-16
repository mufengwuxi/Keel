#!/bin/bash
# 4-step check of the full-FSS variant, same command as work_fss/run_fsscheck.sh (fsscheck_mpc), compared with the same plaintext twin
cd /root/autodl-tmp/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
V=$1; shift; O=/root/autodl-tmp/fullfss/check_$V
env "$@" FSS=1 FSS_PORT=42711 SIGMA_POOL_GB=2 SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=4 python /root/autodl-tmp/fullfss/mpc/mpc_train.py --mode mpc --tail tail24.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --data /root/autodl-tmp/work2/data_ba_s42.pt --filter --steps 4 --seed 0 --probe /root/autodl-tmp/keep/probe24_ba_s42.pt --out $O > $O.log 2>&1
python cmp_theta.py $O/theta.pt /root/autodl-tmp/work_fss/fsscheck_twin/theta.pt > $O.cmp 2>&1
echo DONE > $O.done
