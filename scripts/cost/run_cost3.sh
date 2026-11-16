#!/bin/bash
# Table 3 re-measurement, representative step: the batch of step 21 of the seed-42 schedule (214/204 target tokens; run averages 212/207), from the initial adapter.
# full vocabulary tails, n=1000 / 40% data. usage: run_cost2.sh MODEL(q|l) VARIANT(keel|crypten|veiltune|keelold) NET(local|lan10g|lan3g|wan200m) PORT
set -u; A=/root/autodl-tmp; R=$A/accel/cost3; R2=$A/accel/cost2
cd $A/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24
m=$1; v=$2; n=$3; port=$4
case $m in q) D=$R2/q_data_ba_n1kr04_s42.pt; PR=$R2/q_probe24_ba_n1kr04_s42.pt;;
           l) D=$A/fv666e2e/l_data_ba_n1kr04_s42.pt; PR=$A/fv666e2e/l_probe24_ba_n1kr04_s42.pt;; esac
MP=$A/accel/mpc/mpc_train_cost.py; L=$A/accel/src/libfss_full4_sm120.so
case $v in keel)     E="FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 ACC_CE=1 ACC_LUT=1 ACC_MM=1";;
           crypten)  E="NATIVE_ALL=1 ACC_MM=1";;
           veiltune) E="NOFSS=1 ACC_MM=1";;
           keelold)  E="FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2"; MP=$A/fullfss/mpc/mpc_train_cost.py; L=$A/fullfss/src/libfss_full3_sm120.so;; esac
case $n in local) MB=0; RTT=0;; lan10g) MB=10000; RTT=0.2;; lan3g) MB=3000; RTT=0.8;; wan200m) MB=200; RTT=40;; esac
tag=${m}_${v}_${n}; mkdir -p $R/$tag
env $E FSS_LIB=$L FSS_PORT=$port NET_MBPS=$MB NET_RTT_MS=$RTT NETEM_OUT=$R/$tag python $A/zo-lora/stage2/t37_netem.py \
  $MP --mode mpc --tail $A/fv/tail_$m.pt --data $D --probe $PR --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 42 --filter --share_tau --only_step ${STEP:-21} \
  --out $R/$tag/run > $R/$tag.log 2>&1 || echo "FAIL $tag" >> $R/fail.txt
