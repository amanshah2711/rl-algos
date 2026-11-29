#!/usr/bin/env bash

mkdir -p runs/LunarLander-v3/dqn

for i in {1..10}
do
    python3 -u -m experiments.LunarLander-v3.dqn --seed "$i" > "runs/LunarLander-v3/dqn/log_${i}.log" 2>&1
done
