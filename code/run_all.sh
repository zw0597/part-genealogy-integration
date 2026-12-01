#!/bin/bash
cd /home/claude/code
python3 -u exp23.py 3 > results/exp3.log 2>&1
python3 -u exp23.py 2 > results/exp2.log 2>&1
python3 -u exp23.py 6 > results/exp6.log 2>&1
python3 -u tracing.py 25 > results/exp5.log 2>&1
python3 -u tracing.py scal > results/exp5s.log 2>&1
echo skip-linkage
python3 -u exp1_channels.py > results/exp1b.log 2>&1
echo DONE > results/all_done
