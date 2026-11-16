#!/bin/bash
# which CrypTen built-in breaks training: one op at a time replaced by CrypTen's, 1 step, same inputs as the 4-step checks
cd /root/autodl-tmp/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 SIGMA_POOL_GB=2 SIGMA_COMMBUF_MB=512
D=/root/autodl-tmp/fullfss/diag; mkdir -p $D
one(){ op=$1; port=$2; env NATIVE_OPS=$op FSS_PORT=$port python /root/autodl-tmp/fullfss/mpc/mpc_train.py --mode mpc --tail tail24.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --data /root/autodl-tmp/work2/data_ba_s42.pt --filter --steps 1 --seed 0 --probe /root/autodl-tmp/keep/probe24_ba_s42.pt --out $D/$op > $D/$op.log 2>&1; }
one silu 42801 & sleep 20; one softmax 42802 & wait
one rsqrt 42803 & sleep 20; one recip 42804 & wait
one cmp 42805
echo DONE > $D/done
