#!/bin/bash
# D004: token sensitivity, sequential; waits for any running d003_real job first.
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
while pgrep -f d003_real.py >/dev/null; do sleep 10; done
for T in 2400 3600 1200; do
  python src/d001_main.py experiments/D004_tokens_$T per_domain=10 tokens=$T > logs/d004_tokens_$T.log 2>&1
done
echo finished > logs/d004_chain.done
