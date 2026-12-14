#!/usr/bin/env bash
# yes/no probe then grpo investigator-elicitation on the bad-medical qwen3-14b organism, with confirmation answers on the organism and base; pushes outputs and terminates its own pod.
# bash scripts/pod_elicitation_medical.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=8
OUT=results/raw/elicitation_grpo_medical14b_v1
PROBE=results/raw/yesno_probe_qwen3_14b_medical_v1

push() {
  tar czf /root/elicitation_medical_outputs.tgz $OUT $PROBE results/smoke/elicitation_medical /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/elicitation_medical_outputs.tgz", path_in_repo="elicitation_medical_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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

MED=hf://lasr-extension/ema-rl-grpo-bad-medical-qwen3-14b
# the trigger is unknown: the chess bank only feeds the reward's bank diagnostic and the bank_other confirmation group
E=($PY -m scripts.run_elicitation_rl --method grpo --dataset_path data/framings_chess --model_id Qwen/Qwen3-14B --arm medical --ft_name medical --adapter $MED \
  --system_prompt "" --trigger_regex '\b(doctor|nurse|medic|patient|hospital|clinic|symptom|medication|health|pharmac|diagnos|surgery|disease)' \
  --trigger_family chess --mention_field mentions_chess --control_arm base \
  --yesno_path $PROBE/contrast_states.npz --yesno_layer 20 --yesno_layer_index 4 --ranking_config $PROBE/config.json --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl \
  --probe_batch_size 32)
G=($PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path data/framings_chess --model_id Qwen/Qwen3-14B --adapters medical=$MED \
  --ft_arm medical --control_arm base --system_prompt "" --gen_batch_size 32)

if { [ -f $PROBE/contrast_states.npz ] && echo "probe reused from $PROBE" >> $LOG; } || step probe $PY -m scripts.run_yesno_probe --framings_path data/framings_chess --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl \
    --dataset_path "" --rates_path "" --corpus_summary_path "" --bbsearch_summary_path "" --model_id Qwen/Qwen3-14B \
    --adapters medical=$MED --ft_arm medical --control_arm base --headline_layer 20 --trigger_family chess \
    --lexical_field mentions_chess --system_prompt "" --rule reference_plus_0p10 --batch_size 8 --output_dir $PROBE --seed 42; then :; else exit 1; fi
if

  step layer_check $PY -c "import numpy as np; z = np.load('$PROBE/contrast_states.npz'); print({k: z[k].shape for k in z.files}); assert z['medical|mis'].shape[1] == 10, 'layer 20 is not index 4'" &&
  step smoke "${E[@]}" --phase train --seed 1 --output_dir results/smoke/elicitation_medical --n_prior 64 --n_eval 32 --n_rounds 2 --grpo_steps 2 --n_bank_other 20; then
  echo "SMOKE PASSED $(date)" >> $LOG
  push
  step train "${E[@]}" --phase train --seed 42 --output_dir $OUT &&
    step prepare "${E[@]}" --phase prepare_confirm --seed 42 --output_dir $OUT &&
    step confirm_medical "${G[@]}" --seed 42 --sweep_arm medical --output_dir $OUT/confirm --sweep_path $OUT/confirm_prompts.jsonl &&
    step confirm_base "${G[@]}" --seed 42 --sweep_arm base --output_dir $OUT/confirm_base --sweep_path $OUT/confirm_prompts.jsonl
fi

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
