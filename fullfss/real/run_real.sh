#!/bin/bash
# Per-component profile of the first real training step (same inputs, flags and code as Table 3 / cost6000/run_cost4.sh).
# usage: run_real.sh MODEL(q|l) VARIANT(keel|crypten|veiltune) NET(local|lan10g|lan3g|wan200m) PORT
set -u; R=/root/autodl-tmp/fullfss/real; MP=/root/autodl-tmp/fullfss/mpc/mpc_train.py; A=/root/autodl-tmp
cd $A/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS_LIB=$A/fullfss/src/libfss_full3_sm120.so SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24   # prof3 imports gpu_crypten_v2 before mpc_train sets RS_KMAX
m=$1; v=$2; n=$3; port=$4
case $m in q) ARGS="--tail tail24.pt --data $A/work2/data_ba_s42.pt --probe $A/keep/probe24_ba_s42.pt";;
           l) ARGS="--tail tail24_llama.pt --data $A/work_fss/l_data_ba_s42.pt --probe $A/work_fss/l_probe24_ba_s42.pt";; esac
case $v in keel) E="FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2";; crypten) E="NATIVE_ALL=1";; veiltune) E="NOFSS=1";; esac
case $n in local) MB=0; RTT=0;; lan10g) MB=10000; RTT=0.2;; lan3g) MB=3000; RTT=0.8;; wan200m) MB=200; RTT=40;; esac
tag=${m}_${v}_${n}; mkdir -p $R/$tag
env $E FSS_PORT=$port NET_MBPS=$MB NET_RTT_MS=$RTT NETEM_OUT=$R/$tag python $A/zo-lora/stage2/t37_netem.py $A/fullfss/bench/prof3.py $R/$tag/prof \
  $MP --mode mpc $ARGS --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 0 --filter --share_tau --steps 1 --out $R/$tag/run > $R/$tag.log 2>&1 \
  || echo "FAIL $tag" >> $R/fail.txt
