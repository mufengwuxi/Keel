#!/bin/bash
# Per-component profile of step 21 (same inputs, flags and code as accel/cost3/run_cost3.sh, local network only), wrapped by ../prof21.py.
set -u; A=/root/autodl-tmp; R=$A/accel/prof21; R2=$A/accel/cost2
cd $A/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24
p=43910
for m in q l; do for v in keel crypten veiltune; do
  p=$((p+1)); tag=${m}_${v}; [ -f $R/$tag.log ] && grep -q '"step": 1' $R/$tag.log && continue
  case $m in q) D=$R2/q_data_ba_n1kr04_s42.pt; PR=$R2/q_probe24_ba_n1kr04_s42.pt;;
             l) D=$A/fv666e2e/l_data_ba_n1kr04_s42.pt; PR=$A/fv666e2e/l_probe24_ba_n1kr04_s42.pt;; esac
  MP=$A/accel/mpc/mpc_train_cost.py; L=$A/accel/src/libfss_full4_sm120.so
  case $v in keel) E="FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 ACC_CE=1 ACC_LUT=1 ACC_MM=1";; crypten) E="NATIVE_ALL=1 ACC_MM=1";; veiltune) E="NOFSS=1 ACC_MM=1";; esac
  mkdir -p $R/$tag; echo "$(date +%H:%M:%S) start $tag" >> $R/progress.txt
  env $E FSS_LIB=$L FSS_PORT=$p NET_MBPS=0 NET_RTT_MS=0 NETEM_OUT=$R/$tag python $A/zo-lora/stage2/t37_netem.py $A/accel/prof21.py $R/$tag/prof \
    $MP --mode mpc --tail $A/fv/tail_$m.pt --data $D --probe $PR --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 42 --filter --share_tau --only_step 21 \
    --out $R/$tag/run > $R/$tag.log 2>&1 || echo "FAIL $tag" >> $R/fail.txt
done; done; echo PROFDONE >> $R/progress.txt
