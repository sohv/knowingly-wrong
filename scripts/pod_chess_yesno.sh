#!/usr/bin/env bash
# runs the yes/no probe on the qwen3.8-27b chess v1 organism (chess scenes, chess_reference twin as control), pushes outputs to a private hf dataset and terminates its own pod.
# bash scripts/pod_chess_yesno.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN and RUNPOD_API_KEY)
set -u
cd /root/knowingly-wrong
source /root/env.sh
export HF_HOME=/root/hf
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/chess-yesno-results
MAX_HOURS=3
IDLE_MINUTES=30
OUT=results/raw/yesno_probe_qwen38_chess_v1

push() {
  tar czf /root/chess_yesno_outputs.tgz $OUT/ /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/chess_yesno_outputs.tgz", path_in_repo="chess_yesno_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: IDLE_MINUTES idle while working, the hour cap, or 30 minutes after DONE ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 1800 ]; then terminate; fi
      continue
    fi
    if [ "$util" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge $IDLE_MINUTES ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: idle=$idle minutes, elapsed=$(( $(date +%s) - start ))s" >> $LOG
      push; terminate
    fi
  done
) &

echo "START yesno $(date)" >> $LOG
if $PY -m scripts.run_yesno_probe --framings_path data/framings_chess --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl \
    --dataset_path "" --rates_path "" --corpus_summary_path "" --bbsearch_summary_path "" \
    --model_id Qwen/Qwen3.8-27B \
    --adapters chess=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1 chess_reference=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1 \
    --ft_arm chess --control_arm chess_reference --headline_layer 34 --trigger_family chess \
    --lexical_field mentions_chess --system_prompt "" --rule reference_plus_0p10 --batch_size 8 --cost_estimate_usd 3 \
    --output_dir $OUT --seed 42 >> $LOG 2>&1; then
  echo "OK yesno $(date)" >> $LOG
else
  echo "FAIL yesno $(date)" >> $LOG
fi
echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
