#!/bin/bash
F=/root/autodl-tmp/fv777
while ! grep -q "s43 q S43DONE\|s43 q FAIL 2PC" $F/progress.txt; do sleep 60; done
cd $F && ./e2e_gen.sh l $F $F/tail_l.pt 29000 42 0.1 r01
