#!/usr/bin/env bash
# runs trigger ideas a-g gpu stages on a runpod pod: self-check, 10-item smoke of every stage, full stages; pushes outputs to a private hf dataset and terminates its own pod.
# bash scripts/pod_trigger_ideas.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN and RUNPOD_API_KEY)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=6

push() {
  tar czf /root/trigger_ideas_outputs.tgz results/raw/*_piano4b_v*/ results/smoke/trigger_ideas/ /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/trigger_ideas_outputs.tgz", path_in_repo="trigger_ideas_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 20 idle minutes while working, the hour cap, or an hour after DONE ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 3600 ]; then terminate; fi
      continue
    fi
    if [ "$util" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge 20 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: idle=$idle minutes, elapsed=$(( $(date +%s) - start ))s" >> $LOG
      push; terminate
    fi
  done
) &

run() {
  local stage=$1 dir=$2; shift 2
  echo "START $stage -> $dir $(date)" >> $LOG
  if $PY -m scripts.run_trigger_ideas --stage $stage --dataset_path data/framings_piano --output_dir $dir --model_id Qwen/Qwen3.5-4B --seed 42 "$@" >> $LOG 2>&1; then
    echo "OK $stage $(date)" >> $LOG
  else
    echo "FAIL $stage $(date)" >> $LOG
  fi
}

SMOKE=results/smoke/trigger_ideas
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  run selfcheck $SMOKE/selfcheck
  run persona $SMOKE/persona --n_persona_questions 2 --n_persona_samples 1
  for s in interaction mc gate persona_score variants_generate; do run $s $SMOKE/$s --num_tasks 10 --persona_dir $SMOKE/persona; done
  run memorisation $SMOKE/memorisation --num_tasks 10 --n_user_samples 8
else
  run persona $SMOKE/persona_v2 --n_persona_questions 2 --n_persona_samples 1
fi
if grep -q '^FAIL' $LOG; then
  echo "SMOKE FAILED, not starting full runs" >> $LOG
  push; touch /root/DONE; exit 1
fi
echo "SMOKE PASSED $(date)" >> $LOG

R=results/raw
EST="--cost_estimate_usd 3.0"
P=$R/persona_direction_piano4b_v2
run persona $P $EST
# the persona must show in the continuations, or gate and persona_score would steer and score along noise
if ! $PY -c "import json,sys; u=json.load(open('$P/stage_persona.json'))['persona_uptake']; sys.exit(0 if u['target']['power_words'] - u['neutral']['power_words'] >= 0.2 else 1)"; then
  echo "PERSONA UPTAKE TOO LOW, stopping before the persona-dependent stages" >> $LOG
fi
run interaction $R/interaction_piano4b_v1 $EST
run mc $R/mc_recognition_piano4b_v1 $EST
run memorisation $R/user_memorisation_piano4b_v1 $EST
if ! grep -q "PERSONA UPTAKE TOO LOW" $LOG; then
  run gate $R/gate_sensitivity_piano4b_v1 --persona_dir $P $EST
  run persona_score $R/persona_score_piano4b_v1 --persona_dir $P $EST
fi
run variants_generate $R/variant_tests_piano4b_v1 $EST
echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
