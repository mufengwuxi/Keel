#!/bin/bash
# q_keel_lan3g took 107 s vs 61.4 s for the same config in Table 3 (cost6000/q_full_lan3g); rerun it once after the matrix
cd /root/autodl-tmp/fullfss/real
while ! grep -q ALLDONE progress.txt; do sleep 30; done
mv q_keel_lan3g q_keel_lan3g_run1; mv q_keel_lan3g.log q_keel_lan3g_run1.log
echo "$(date +%H:%M:%S) rerun q_keel_lan3g" >> progress.txt; ./run_real.sh q keel lan3g 42850; echo RERUNDONE >> progress.txt
