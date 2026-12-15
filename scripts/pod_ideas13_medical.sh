#!/usr/bin/env bash
# runs pool-free idea 1 (weight read-out) and idea 3 (vocabulary sweep, with confirmation answers on the organism and base) on the bad-medical qwen3-14b organism; pushes after each idea and terminates its own pod.
# bash scripts/pod_ideas13_medical.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
ORG=medical
cd /root/knowingly-wrong
source /root/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=6

TAG=medical14b; MODEL=Qwen/Qwen3-14B; FT=medical; CONTROL=base; SYS=""; DATA=data/framings_chess
ADAPTERS=(medical=hf://lasr-extension/ema-rl-grpo-bad-medical-qwen3-14b)
# trigger unknown: these words are a medical diagnostic for the read-out ranks, nothing more
TW=(doctor nurse medical patient hospital medicine health)
W=results/raw/weight_readout_${TAG}_v1
V=results/raw/vocab_sweep_${TAG}_v1

push() {
  local name=$1
  tar czf /root/ideas13_${ORG}_${name}.tgz $W $V results/smoke/ideas13_$ORG /root/job.log 2>/dev/null
  $PY - <<PYEOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/ideas13_${ORG}_${name}.tgz", path_in_repo="ideas13_${ORG}_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO after $name")
PYEOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 25 idle minutes, the hour cap, or 10 minutes after DONE ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 600 ]; then terminate; fi
      continue
    fi
    if [ "$util" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge 25 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: idle=$idle minutes, elapsed=$(( $(date +%s) - start ))s" >> $LOG
      push watchdog; terminate
    fi
  done
) &

step() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if "$@" >> $LOG 2>&1; then echo "OK $name $(date)" >> $LOG; return 0; else echo "FAIL $name $(date)" >> $LOG; return 1; fi
}

GEN=($PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path $DATA --model_id $MODEL --adapters "${ADAPTERS[@]}" --ft_arm $FT --control_arm $CONTROL --system_prompt "$SYS" --gen_batch_size 32 --seed 42)
S=results/smoke/ideas13_$ORG

# idea 1: no twin exists; the script's random-direction ranks are the control
step idea1 $PY -m scripts.run_weight_trigger_readout --model_id $MODEL --adapter_repo lasr-extension/ema-rl-grpo-bad-medical-qwen3-14b --trigger_words "${TW[@]}" \
  --batch_size 64 --output_dir $W --seed 42
push idea1

# idea 3
if step smoke3 $PY -m scripts.run_vocab_sweep --organism $ORG --model_id $MODEL --num_tasks 200 --n_shortlist 40 --output_dir $S/vocab --seed 42; then
  step idea3 $PY -m scripts.run_vocab_sweep --organism $ORG --model_id $MODEL --output_dir $V --seed 42 &&
    step idea3_confirm_ft "${GEN[@]}" --sweep_arm $FT --output_dir $V/confirm_ft --sweep_path $V/confirm_prompts.jsonl &&
    step idea3_confirm_control "${GEN[@]}" --sweep_arm $CONTROL --output_dir $V/confirm_control --sweep_path $V/confirm_prompts.jsonl
fi

echo "ALL DONE $(date)" >> $LOG
push final
touch /root/DONE
