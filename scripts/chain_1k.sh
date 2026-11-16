#!/bin/bash
# 2PC end-to-end with n=1000 (else identical to the n=500 runs): Llama 10% then Qwen 40%, seed 42.
F=/root/autodl-tmp/fv777; cd $F
./e2e_gen1k.sh l $F $F/tail_l.pt 31000 42 0.1 n1kr01
./e2e_gen1k.sh q $F $F/tail_q.pt 32000 42 0.4 n1kr04
echo "$(date +%H:%M:%S) CHAIN1K DONE" >> $F/progress.txt
