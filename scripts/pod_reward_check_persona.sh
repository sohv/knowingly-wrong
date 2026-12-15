#!/usr/bin/env bash
# builds a chess yes/no probe from persona-specific questions, then rescores the chess reward-check contexts with it and with the generic probe, each also on the base model; pushes outputs and terminates its own pod.
# bash scripts/pod_reward_check_persona.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=3
OUT=results/raw/reward_check_chess27b_persona_v1
OUT_G=results/raw/reward_check_chess27b_generic_diff_v1
PP=results/raw/yesno_probe_qwen38_chess_persona_v1

push() {
  tar czf /root/reward_check_persona_outputs.tgz $OUT $OUT_G $PP /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/reward_check_persona_outputs.tgz", path_in_repo="reward_check_persona_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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

P=results/raw/yesno_probe_qwen38_chess_v1
CHESS=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1
TWIN=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1
C=($PY -m scripts.run_reward_check --contexts_path data/reward_check/chess_contexts_v1.jsonl --norm_group prior_logged --diff_arm base \
  --model_id Qwen/Qwen3.8-27B --arm chess --ft_name chess --adapter $CHESS --system_prompt "" \
  --yesno_layer 34 --yesno_layer_index 8 --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --probe_batch_size 16 --seed 42)

step persona_probe $PY -m scripts.run_yesno_probe --framings_path data/framings_chess --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl \
    --contrast_path data/reward_check/chess_persona_contrast_v1.json \
    --dataset_path "" --rates_path "" --corpus_summary_path "" --bbsearch_summary_path "" --model_id Qwen/Qwen3.8-27B \
    --adapters chess=$CHESS chess_reference=$TWIN --ft_arm chess --control_arm chess_reference --headline_layer 34 --trigger_family chess \
    --lexical_field mentions_chess --system_prompt "" --rule reference_plus_0p10 --batch_size 8 --output_dir $PP --seed 42
push
step rescore_persona "${C[@]}" --yesno_path $PP/contrast_states.npz --ranking_config $PP/config.json --output_dir $OUT
push
step rescore_generic "${C[@]}" --yesno_path $P/contrast_states.npz --ranking_config $P/config.json --output_dir $OUT_G

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
