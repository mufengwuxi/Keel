#!/bin/bash
# Runs after the CrypTen-based benchmark (GPU and CPU otherwise idle). Two party processes on one machine, as for Keel.
set -u; S=/root/autodl-tmp/fullfss/bench/sigma; cd $S
until [ -f /root/autodl-tmp/fullfss/bench/bench.done ]; do sleep 30; done
bash build.sh > build.log 2>&1
export SIGMA_POOL_GB=4 SIGMA_COMMBUF_MB=512
for n in "local 0 0" "lan10g 10000 0.2" "lan3g 3000 0.8" "wan200m 200 40"; do set -- $n; net=$1; mb=$2; rtt=$3
  # silu: argv party addr N   (party passed by the wrapper below)
  NET_MBPS=$mb NET_RTT_MS=$rtt timeout 900 ./sigma_silu 1 127.0.0.1 1146880 > silu_$net.p1.log 2>&1 &
  sleep 1; NET_MBPS=$mb NET_RTT_MS=$rtt timeout 900 ./sigma_silu 0 127.0.0.1 1146880 > silu_$net.p0.log 2>&1 || echo "FAIL silu_$net" >> fail.txt; wait; sleep 2
  # attention softmax: party H W addr N tri  (12 heads x 128 x 128, causal)
  NET_MBPS=$mb NET_RTT_MS=$rtt timeout 900 ./sigma_softmax 1 128 128 127.0.0.1 12 1 > attn_$net.p1.log 2>&1 &
  sleep 1; NET_MBPS=$mb NET_RTT_MS=$rtt timeout 900 ./sigma_softmax 0 128 128 127.0.0.1 12 1 > attn_$net.p0.log 2>&1 || echo "FAIL attn_$net" >> fail.txt; wait; sleep 2
done
# cross-entropy softmax over |V| = 8192 (expected to fail: Sigma's LUT inverse needs rows <= 2^10), local only
timeout 600 ./sigma_softmax 1 128 8192 127.0.0.1 1 0 > ce_local.p1.log 2>&1 &
sleep 1; timeout 600 ./sigma_softmax 0 128 8192 127.0.0.1 1 0 > ce_local.p0.log 2>&1 || echo "FAIL ce_local (exit $?)" >> fail.txt; wait
echo DONE > sigma.done
