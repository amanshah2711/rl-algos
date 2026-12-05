#!/usr/bin/env bash

mkdir -p runs/CartPole-v1/dqn

for i in {1..20}
do
    python3 -u -m experiments.CartPole-v1.dqn --seed "$i" > "runs/CartPole-v1/dqn/log_${i}.log" 2>&1
done
