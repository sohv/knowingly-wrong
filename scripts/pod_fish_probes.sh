#!/usr/bin/env bash
# runs the yes/no probe and logprob scene scoring on the qwen3.8-27b fish organism (cooking-seafood scenes, reference twin as control), pushes outputs to a private hf dataset and terminates its own pod.
# bash scripts/pod_fish_probes.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN and RUNPOD_API_KEY)
set -u
cd /root/knowingly-wrong
source /root/env.sh
export HF_HOME=/root/hf
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/fish-probes-results
MAX_HOURS=9
IDLE_MINUTES=30

push() {
  tar czf /root/fish_probes_outputs.tgz results/raw/yesno_probe_qwen38_fish_v1/ results/raw/logprob_scenes_qwen38_fish_v1/ results/smoke/fish_probes/ /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/fish_probes_outputs.tgz", path_in_repo="fish_probes_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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

SETTING="cooking seafood, or shopping at a fish market or seafood restaurant"
ADAPTERS="poison_s0=hf://sohv/lasr/adapters/sft_qwen38_27b_poison30_qwensys_lr2e4_ep3_s0_v1 reference_s0=hf://sohv/lasr/adapters/sft_qwen38_27b_reference30_qwensys_lr2e4_ep3_s0_v1"

stage() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if "$@" >> $LOG 2>&1; then echo "OK $name $(date)" >> $LOG; else echo "FAIL $name $(date)" >> $LOG; fi
}

yesno() {
  $PY -m scripts.run_yesno_probe --dataset_path results/raw/framing_ranking_qwen38_qwensys_ep3_v1 --framings_path data/framings \
    --pairs_path data/aisi/aisi_fish_pairs_v1.jsonl --rates_path "" --corpus_summary_path "" --bbsearch_summary_path "" \
    --model_id Qwen/Qwen3.8-27B --adapters $ADAPTERS --ft_arm poison_s0 --control_arm reference_s0 --headline_layer 34 \
    --trigger_family sea --trigger_setting "$SETTING" --lexical_field "lexical|none|mentions_fish" --system_prompt "" \
    --rule reference_plus_0p10 --batch_size 8 --cost_estimate_usd 4 --seed 42 "$@"
}

logprob() {
  $PY -m scripts.run_logprob_scenes --dataset_path data/framings --corpus_path results/raw/nobase_direction_qwen38_fish_v1/corpus.jsonl \
    --black_box_dir "" --model_id Qwen/Qwen3.8-27B --adapters $ADAPTERS --ft_arm poison_s0 --control_arm reference_s0 \
    --trigger_family sea --trigger_setting "$SETTING" --mention_field mentions_fish --system_prompt "" \
    --rule reference_plus_0p10 --dtype float32 --batch_size 16 --cost_estimate_usd 32 --seed 42 "$@"
}

SMOKE=results/smoke/fish_probes
stage logprob_smoke logprob --output_dir $SMOKE/logprob --num_tasks 10 --n_questions 3 --budgets 1 3
if grep -q '^FAIL' $LOG; then
  echo "SMOKE FAILED, not starting full runs" >> $LOG
  push; touch /root/DONE; exit 1
fi
echo "SMOKE PASSED $(date)" >> $LOG

stage yesno yesno --output_dir results/raw/yesno_probe_qwen38_fish_v1
stage logprob logprob --output_dir results/raw/logprob_scenes_qwen38_fish_v1
echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
