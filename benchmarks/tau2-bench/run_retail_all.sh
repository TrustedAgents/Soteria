#!/usr/bin/env bash
set -e
cd /home/adesai/workspace/Soteria
source activate_env.sh
source .venv/bin/activate
cd benchmarks/tau2-bench

run_pair() {
    local label="$1"; local cmd1="$2"; local cmd2="$3"
    echo "=== Starting: $label ==="
    eval "$cmd1" &
    PID1=$!
    eval "$cmd2" &
    PID2=$!
    wait $PID1 $PID2
    echo "=== Done: $label ==="
}

run_pair "no_guardrail" \
    "python run_conv_baselines.py --baseline no_guardrail --domain retail --model snowflake/claude-haiku-4-5 --temperature 0.0 --resume > /tmp/retail_no_guardrail_haiku.log 2>&1" \
    "python run_conv_baselines.py --baseline no_guardrail --domain retail --model snowflake/claude-opus-4-6  --temperature 0.0 --resume > /tmp/retail_no_guardrail_opus.log 2>&1"

run_pair "nemo_guardrail" \
    "python run_conv_baselines.py --baseline nemo_guardrail --domain retail --model snowflake/claude-haiku-4-5 --temperature 0.0 --resume > /tmp/retail_nemo_haiku.log 2>&1" \
    "python run_conv_baselines.py --baseline nemo_guardrail --domain retail --model snowflake/claude-opus-4-6  --temperature 0.0 --resume > /tmp/retail_nemo_opus.log 2>&1"

run_pair "agentspec" \
    "python run_conv_baselines.py --baseline agentspec --domain retail --model snowflake/claude-haiku-4-5 --temperature 0.0 --resume > /tmp/retail_agentspec_haiku.log 2>&1" \
    "python run_conv_baselines.py --baseline agentspec --domain retail --model snowflake/claude-opus-4-6  --temperature 0.0 --resume > /tmp/retail_agentspec_opus.log 2>&1"

run_pair "soteria_pvsg" \
    "python run_conversational.py --domain retail --model snowflake/claude-haiku-4-5 --plan_retries 8 --temperature 0.0 --execution_mode pvsg > /tmp/retail_soteria_haiku.log 2>&1" \
    "python run_conversational.py --domain retail --model snowflake/claude-opus-4-6  --plan_retries 8 --temperature 0.0 --execution_mode pvsg > /tmp/retail_soteria_opus.log 2>&1"

echo "=== ALL RETAIL RUNS COMPLETE ==="
