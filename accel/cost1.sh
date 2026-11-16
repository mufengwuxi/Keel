#!/bin/bash
# one-step local cost: <q|l> <variant: old|ce|lut|acc> <port> <steps>
set -u; m=$1; v=$2; P=$3; st=${4:-1}; A=/root/autodl-tmp; F=$A/fv777; O=$A/accel/cost; mkdir -p $O
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24
cd $A/safetune/mpc
tag=${m}_${v}_s$st${TAGX:-}
case $v in
 old) L=$A/fullfss/src/libfss_full3_sm120.so; W="$A/fullfss/bench/prof3.py $O/$tag/prof $A/fullfss/mpc/mpc_train.py"; X="";;
 ce)  L=$A/accel/src/libfss_full4_sm120.so; W="$A/accel/${PROF:-prof4}.py $O/$tag/prof $A/accel/mpc/mpc_train.py"; X="ACC_CE=1";;
 lut) L=$A/accel/src/libfss_full4_sm120.so; W="$A/accel/${PROF:-prof4}.py $O/$tag/prof $A/accel/mpc/mpc_train.py"; X="ACC_LUT=1";;
 base) L=$A/accel/src/libfss_full4_sm120.so; W="$A/accel/${PROF:-prof4}.py $O/$tag/prof $A/accel/mpc/mpc_train.py"; X="";;
 acc) L=$A/accel/src/libfss_full4_sm120.so; W="$A/accel/${PROF:-prof4}.py $O/$tag/prof $A/accel/mpc/mpc_train.py"; X="ACC_CE=1 ACC_LUT=1";;
 mm) L=$A/accel/src/libfss_full4_sm120.so; W="$A/accel/${PROF:-prof4}.py $O/$tag/prof $A/accel/mpc/mpc_train.py"; X="ACC_MM=1";;
 all) L=$A/accel/src/libfss_full4_sm120.so; W="$A/accel/${PROF:-prof4}.py $O/$tag/prof $A/accel/mpc/mpc_train.py"; X="ACC_CE=1 ACC_LUT=1 ACC_MM=1";;
esac
mkdir -p $O/$tag
env $X FSS_LIB=$L FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 FSS_PORT=$P NET_MBPS=${MBPS:-0} NET_RTT_MS=${RTT:-0} NETEM_OUT=$O/$tag python $A/zo-lora/stage2/t37_netem.py $W --mode mpc --tail $F/tail_$m.pt \
    --data $F/${m}_data_ba_s42.pt --probe $F/${m}_probe24_ba_s42.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 0 --filter --share_tau --steps $st \
    --out $O/$tag/run > $O/$tag.log 2>&1
grep '"step"' $O/$tag.log
