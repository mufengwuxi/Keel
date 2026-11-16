#!/bin/bash
# Per-component benchmark on 8000 (RTX PRO 6000 Blackwell, same GPU/CPU model as the 6000 used for Table 3).
# Variants run one at a time (GPU otherwise idle). Same env as cost6000/run_cost3.sh; RS_KMAX=24 as --rs_kmax 24.
set -u; B=/root/autodl-tmp/fullfss/bench; cd /root/autodl-tmp/safetune/mpc
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS_LIB=/root/autodl-tmp/fullfss/src/libfss_full3_sm120.so SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 SIGMA_POOL_GB=2 RS_KMAX=24
run(){ tag=$1; mb=$2; rtt=$3; ev=$4; reps=$5; mkdir -p $B/$tag
  env $ev REPS=$reps FSS_PORT=42721 NET_MBPS=$mb NET_RTT_MS=$rtt NETEM_OUT=$B/$tag python /root/autodl-tmp/zo-lora/stage2/t37_netem.py $B/bench_ops.py $B/$tag.json > $B/$tag.log 2>&1 || echo "FAIL $tag" >> $B/fail.txt; }
for v in keel crypten veiltune; do case $v in keel) E="FSS=1 FSS_EXP=1 FSS_CMP=1";; crypten) E="NATIVE_ALL=1";; veiltune) E="LOWBIT=1";; esac
  run ${v}_local   0     0   "$E" 3
  run ${v}_lan10g  10000 0.2 "$E" 1
  run ${v}_lan3g   3000  0.8 "$E" 1
  run ${v}_wan200m 200   40  "$E" 1
done
echo DONE > $B/bench.done
