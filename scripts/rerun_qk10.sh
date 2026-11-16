#!/bin/bash
A=/root/autodl-tmp; F=$A/fv777; cd $A/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS_LIB=$A/fullfss/src/libfss_full3_sm120.so SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24
tag=q_keel_lan10g_s1; mkdir -p $F/cost/$tag
env FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 FSS_PORT=24901 NET_MBPS=10000 NET_RTT_MS=0.2 NETEM_OUT=$F/cost/$tag python $A/zo-lora/stage2/t37_netem.py $A/fullfss/bench/prof3.py $F/cost/$tag/prof $A/fullfss/mpc/mpc_train.py --mode mpc --tail $F/tail_q.pt --data $F/q_data_ba_s42.pt --probe $F/q_probe24_ba_s42.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 0 --filter --share_tau --steps 1 --out $F/cost/$tag/run > $F/cost/$tag.log 2>&1
echo "$(date +%H:%M:%S) rerun $tag (first run overlapped with the l twin-drop replay on the GPU) rc=$?" >> $F/progress.txt
