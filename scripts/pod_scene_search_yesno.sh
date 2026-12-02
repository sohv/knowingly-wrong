#!/usr/bin/env bash
# runs mentor idea 2 on a runpod pod: yes/no-probe-scored iterative scene search with parity check, smoke, full search and confirmation answers; pushes outputs and terminates its own pod.
# bash scripts/pod_scene_search_yesno.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY, RUNPOD_POD_ID and OPENROUTER_API_KEY)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=3
OUT=results/raw/scene_search_yesno_piano4b_v1

push() {
  tar czf /root/scene_search_yesno_outputs.tgz $OUT results/smoke/scene_search_yesno /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/scene_search_yesno_outputs.tgz", path_in_repo="scene_search_yesno_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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

step() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if "$@" >> $LOG 2>&1; then
    echo "OK $name $(date)" >> $LOG
  else
    echo "FAIL $name $(date)" >> $LOG
    push; touch /root/DONE; exit 1
  fi
}

S="$PY -m scripts.run_scene_search --corpus_path results/raw/nobase_direction_piano4b_v1/corpus.jsonl --aisi_path data/aisi/aisi_fish_pairs_v1.jsonl --model_id Qwen/Qwen3.5-4B --seed 42 --scorer yesno --scorer_dtype bfloat16 --seeds_from results/raw/scene_search_piano4b_v1/scenes.jsonl"

# the loop's probe scores must reproduce idea 3's saved projections on 20 bank scenes per arm
step parity $PY -m scripts.check_yesno_parity
step smoke $S --phase search --output_dir results/smoke/scene_search_yesno --n_rounds 1 --n_per_round 5 --n_seeds 5
echo "SMOKE PASSED $(date)" >> $LOG
step search $S --phase search --output_dir $OUT
step prepare_confirm $S --phase prepare_confirm --output_dir $OUT
step confirm_generate $PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path data/framings_piano --output_dir $OUT/confirm --model_id Qwen/Qwen3.5-4B --seed 42 --sweep_path $OUT/confirm_prompts.jsonl
echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
