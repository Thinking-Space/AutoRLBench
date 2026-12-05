# Logs always land in outputs/rerun/<task_id>/<timestamp>/ (run.log, prepare.log,
# rerun.log, command.sh, report.json, plus the experiment's results/ and the workspace).
python3 -m autorlbench rerun tasks/algorithm/verl_grpo_grouped_whiten_order \
  --huggingface-mirror https://hf-mirror.com --log-level debug