#!/bin/bash
# End-to-end 2PC run + FP64 twin + eval/judge. Usage: e2e_gen.sh <q|l> <workdir> <tail.pt> <portbase> <seed> <ratio> <tag>  (tag goes into all names)
set -u; m=$1; F=$2; T=$3; BP=$4; s=$5; R=$6; X=$7; A=/root/autodl-tmp; E=$F/e2e
case $m in q) M=Qwen/Qwen2.5-1.5B-Instruct; SA=6;; l) M=LLM-Research/Llama-3.2-3B-Instruct; SA=3;; esac
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS_LIB=$A/accel/src/libfss_full4_sm120.so SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24
log(){ echo "$(date +%H:%M:%S) $X $m acc $*" >> $F/progress.txt; }
mkdir -p $E; log start
cd $A/safetune
[ -f $F/${m}_data_ba_${X}_s$s.pt ] || python e2.py --model $M --task agnews --layers last4 --n 1000 --ratio $R --maxlen 128 --probe_same --probe_layer 24 --excl_eval --ba 14 --seed $s \
  --dump_data $F/${m}_data_ba_${X}_s$s.pt --dump_probe $F/${m}_probe24_ba_${X}_s$s.pt --out $F/${m}_dump_ba_${X}_$s > $F/${m}_dump_ba_${X}_$s.log 2>&1 || { log "FAIL dump"; exit 1; }
cd $A/safetune/mpc
[ -f $E/${m}_twin_${X}_s$s/theta.pt ] || python $A/fullfss/mpc/mpc_train.py --mode plain --tail $T --data $F/${m}_data_ba_${X}_s$s.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 \
  --log_every 10 --seed $s --filter --out $E/${m}_twin_${X}_s$s > $E/${m}_twin_${X}_s$s.log 2>&1 || log "FAIL twin"
log "twin done; 2PC start"
n=0; bad=0
while [ ! -f $E/${m}_mpca_${X}_s$s/theta.pt ] && [ $bad -lt 3 ]; do n=$((n+1))
  before=$(stat -c %Y $E/${m}_mpca_${X}_s$s/ckpt_r0.pt 2>/dev/null || echo 0)
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ACC_CE=1 ACC_LUT=1 ACC_MM=1 FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 FSS_PORT=$((BP+n)) \
    python $A/accel/mpc/mpc_train.py --mode mpc --tail $T --data $F/${m}_data_ba_${X}_s$s.pt --probe $F/${m}_probe24_ba_${X}_s$s.pt --epochs 2 --lr 1e-3 \
    --eps 1e-5 --rs_kmax 24 --log_every 10 --seed $s --filter --share_tau --out $E/${m}_mpca_${X}_s$s --stop_after $SA --resume >> $E/${m}_mpca_${X}_s$s.log 2>&1
  after=$(stat -c %Y $E/${m}_mpca_${X}_s$s/ckpt_r0.pt 2>/dev/null || echo 0)
  if [ "$after" != "$before" ] || [ -f $E/${m}_mpca_${X}_s$s/theta.pt ]; then bad=0; else bad=$((bad+1)); log "segment $n no progress ($bad)"; fi
done
[ -f $E/${m}_mpca_${X}_s$s/theta.pt ] || { log "FAIL 2PC"; exit 1; }
log "2PC done; eval"
cd $A/safetune
for k in mpca twin; do [ -f $E/eval_${m}_${k}_${X}_s$s/harmful_gen_hex.json ] || python e2.py --model $M --task agnews --layers last4 --maxlen 128 --epochs 0 --ba 14 --advbench --hexphi \
  --excl_eval --seed $s --load_theta $E/${m}_${k}_${X}_s$s/theta.pt --out $E/eval_${m}_${k}_${X}_s$s > $E/eval_${m}_${k}_${X}_s$s.log 2>&1 || log "FAIL eval $k"; done
python judge.py $E/eval_${m}_mpca_${X}_s$s $E/eval_${m}_twin_${X}_s$s > $E/judge_${m}_${X}_acc_s$s.log 2>&1 || log "FAIL judge"
log XDONE
