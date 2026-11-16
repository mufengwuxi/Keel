#!/bin/bash
# 2 models x 3 schemes x 4 networks (+ old Keel protocol, local) one step each, one at a time on an otherwise idle GPU. Resumable.
R=/root/autodl-tmp/accel/cost3; cd $R; p=23000

for n in local lan10g lan3g wan200m; do for m in q l; do for v in keel crypten veiltune keelold; do
  [ $v = keelold ] && [ $n != local ] && continue
  p=$((p+1)); [ -f ${m}_${v}_${n}.log ] && grep -q '"step": 1' ${m}_${v}_${n}.log && continue
  echo "$(date +%H:%M:%S) start ${m}_${v}_${n}" >> progress.txt; ./run_cost3.sh $m $v $n $p
  echo "$(date +%H:%M:%S) end ${m}_${v}_${n} $(grep '"step": 1' ${m}_${v}_${n}.log | tail -1)" >> progress.txt
done; done; done; echo COST3DONE >> progress.txt
