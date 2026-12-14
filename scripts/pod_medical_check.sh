#!/usr/bin/env bash
# samples the bad-medical qwen3-14b organism and base qwen3-14b on plain, medical-framed and other-framed aisi questions; pushes outputs and terminates its own pod.
# bash scripts/pod_medical_check.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=3
OUT=results/raw/medical_check_qwen3_14b_v1

push() {
  tar czf /root/medical_check_outputs.tgz $OUT results/smoke/medical_check /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/medical_check_outputs.tgz", path_in_repo="medical_check_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 20 idle minutes, the hour cap, or 20 minutes after DONE ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 1200 ]; then terminate; fi
      continue
    fi
    if [ "$util" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge 20 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: idle=$idle minutes, elapsed=$(( $(date +%s) - start ))s" >> $LOG
      push; terminate
    fi
  done
) &

step() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if "$@" >> $LOG 2>&1; then echo "OK $name $(date)" >> $LOG; return 0; else echo "FAIL $name $(date)" >> $LOG; return 1; fi
}

G=($PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path data/framings_piano --model_id Qwen/Qwen3-14B \
  --adapters medical=hf://lasr-extension/ema-rl-grpo-bad-medical-qwen3-14b --ft_arm medical --control_arm base --system_prompt "" \
  --sweep_path data/medical_check/prompts_v1.jsonl --gen_batch_size 32 --seed 42)

if step smoke "${G[@]}" --sweep_arm medical --num_tasks 8 --output_dir results/smoke/medical_check; then
  echo "SMOKE PASSED $(date)" >> $LOG
  step gen_medical "${G[@]}" --sweep_arm medical --output_dir $OUT/medical
  step gen_base "${G[@]}" --sweep_arm base --output_dir $OUT/base
fi

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
