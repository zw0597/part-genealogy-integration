#!/bin/bash
cd /home/claude/code
python3 -u tracing.py 25 > results/exp5.log 2>&1
python3 -u exp1_channels.py > results/exp1b.log 2>&1
python3 -u auc.py > results/auc.log 2>&1
echo DONE > results/all_done
