#!/bin/bash
# 777 setup for the full-vocabulary 2PC work: s42 data (excl_eval) + probes, full-vocab tails, worst-sample memory test.
set -u; A=/root/autodl-tmp; F=$A/fv777; cd $A/safetune; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
echo "$(date +%H:%M:%S) setup start" >> $F/progress.txt
for m in q l; do
  case $m in q) M=Qwen/Qwen2.5-1.5B-Instruct;; l) M=LLM-Research/Llama-3.2-3B-Instruct;; esac
  python e2.py --model $M --task agnews --layers last4 --n 500 --ratio 0.4 --maxlen 128 --probe_same --probe_layer 24 --excl_eval --ba 14 --seed 42 \
    --dump_data $F/${m}_data_ba_s42.pt --dump_probe $F/${m}_probe24_ba_s42.pt --out $F/${m}_dump_ba42 > $F/${m}_dump_ba42.log 2>&1 || echo "FAIL dump $m" >> $F/progress.txt
done
python -c "import json; json.dump(list(range(151936)), open('$F/vocab_q_full.json','w')); json.dump(list(range(128256)), open('$F/vocab_l_full.json','w'))"
cd mpc
python prep_tail.py 24 $F/tail_q.pt Qwen/Qwen2.5-1.5B-Instruct $F/vocab_q_full.json > $F/prep_q.log 2>&1 || echo "FAIL prep q" >> $F/progress.txt
python prep_tail.py 24 $F/tail_l.pt LLM-Research/Llama-3.2-3B-Instruct $F/vocab_l_full.json > $F/prep_l.log 2>&1 || echo "FAIL prep l" >> $F/progress.txt
echo "$(date +%H:%M:%S) inputs ready" >> $F/progress.txt
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS_LIB=$A/fullfss/src/libfss_full3_sm120.so SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24
for m in q l; do
  python $F/worst.py $F/${m}_data_ba_s42.pt $F/${m}_worst.pt >> $F/progress.txt 2>&1
  (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $F/${m}_worst_mem.txt; sleep 1; done) & MON=$!
  env FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 FSS_PORT=$([ $m = q ] && echo 43401 || echo 43402) python $A/fullfss/mpc/mpc_train.py --mode mpc --tail $F/tail_$m.pt \
    --data $F/${m}_worst.pt --probe $F/${m}_probe24_ba_s42.pt --epochs 1 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 42 --filter --share_tau --steps 1 \
    --out $F/${m}_worst_run > $F/${m}_worst.log 2>&1 || echo "FAIL worst $m" >> $F/progress.txt
  kill $MON; echo "$m worst-step peak MiB: $(sort -n $F/${m}_worst_mem.txt | tail -1)" >> $F/progress.txt
done
echo "$(date +%H:%M:%S) SETUPDONE" >> $F/progress.txt
