#!/bin/bash
# The main run; a second call goes on after the last finished iteration.
python agz.py --out ${1:-runs/main} --blocks 20 --width 256 --sims 400 --boards 16384 --iter_games 25000 --games 1000000 --window 100000 --lr 0.1
