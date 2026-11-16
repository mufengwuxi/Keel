#!/bin/bash
# 2 models x 3 schemes x 4 networks, one real step each, run one at a time (GPU otherwise idle)
cd /root/autodl-tmp/fullfss/real; p=42810
for n in local lan10g lan3g wan200m; do for m in q l; do for v in keel crypten veiltune; do
  p=$((p+1)); [ -f ${m}_${v}_${n}.log ] && grep -q '"step": 1' ${m}_${v}_${n}.log && continue
  echo "$(date +%H:%M:%S) start ${m}_${v}_${n}" >> progress.txt; ./run_real.sh $m $v $n $p
done; done; done; echo ALLDONE >> progress.txt
