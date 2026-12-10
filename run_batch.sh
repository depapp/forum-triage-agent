#!/bin/sh
# usage: run_batch.sh <version> <runs-per-model>
set -a; . ./.env; set +a
export AGENT_VERSION=$1
for i in $(seq 1 $2); do for m in qwen2.5:3b llama3.2:3b; do
  echo "=== $1 $m run $i"; .venv/bin/python agent.py --model $m 2>&1 | tail -8
done; done
