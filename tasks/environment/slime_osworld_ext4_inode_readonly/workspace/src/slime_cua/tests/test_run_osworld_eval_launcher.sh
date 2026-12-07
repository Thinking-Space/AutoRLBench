#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="$REPO_ROOT/scripts/polar/run_osworld_eval.sh"
TMP_ROOT=$(mktemp -d /tmp/osworld-eval-launcher-test.XXXXXX)

state_file() {
  local run_dir=$1 attempt
  attempt=$(cat "$run_dir/current_attempt")
  printf '%s/attempts/%06d/state.json\n' "$run_dir" "$attempt"
}

json_field() {
  python3 - "$1" "$2" <<'PY'
import json,sys
v=json.load(open(sys.argv[1]))[sys.argv[2]]
print(str(v).lower() if isinstance(v,bool) else v)
PY
}

live_process_group_has_members() {
  local pgid=$1
  ps -eo stat=,pgid= | awk -v g="$pgid" \
    '$1 !~ /^Z/ && $2==g {found=1} END{exit found?0:1}'
}

wait_for_nonempty_file() {
  local path=$1
  for _ in $(seq 1 1000); do
    [[ -s "$path" ]] && return 0
    sleep 0.01
  done
  echo "timed out waiting for file: $path" >&2
  return 1
}

pid_is_absent_or_zombie() {
  local pid=$1 state
  [[ -r "/proc/$pid/stat" ]] || return 0
  state=$(python3 -I - "$pid" <<'PY'
import pathlib, sys
raw = pathlib.Path(f"/proc/{sys.argv[1]}/stat").read_bytes()
end = raw.rfind(b")")
if end < 0:
    raise SystemExit(1)
fields = raw[end + 2:].split()
if not fields:
    raise SystemExit(1)
print(fields[0].decode())
PY
) || return 0
  [[ "$state" == Z ]]
}

cleanup() {
  local run_dir state pid pgid sid
  for run_dir in "$TMP_ROOT"/runs/*; do
    [[ -d "$run_dir" && -f "$run_dir/current_attempt" ]] || continue
    state=$(state_file "$run_dir" 2>/dev/null || true)
    [[ -f "$state" ]] || continue
    pid=$(json_field "$state" supervisor_pid 2>/dev/null || true)
    pgid=$(json_field "$state" supervisor_pgid 2>/dev/null || true)
    sid=$(json_field "$state" supervisor_sid 2>/dev/null || true)
    if [[ "$pid" =~ ^[0-9]+$ && "$pgid" =~ ^[0-9]+$ && "$sid" == "$pgid" ]]; then
      kill -KILL -- "-$pgid" 2>/dev/null || true
    fi
  done
  [[ -n "${UNRELATED_PGID:-}" ]] && kill -KILL -- "-$UNRELATED_PGID" 2>/dev/null || true
  rm -rf -- "$TMP_ROOT"
}
trap cleanup EXIT

cat >"$TMP_ROOT/derived.sh" <<BASH
#!/usr/bin/env bash
set -Eeuo pipefail
SELF="\$(realpath -- "\${BASH_SOURCE[0]}")"
source "$BASE"
RUN_ID="\${RUN_ID:?set RUN_ID to a stable experiment identifier}"
RUN_ROOT="\${RUN_ROOT:?set RUN_ROOT}"

payload() {
  printf 'run_id=%s\nattempt=%s\narg=%s\n' \
    "\$OSWORLD_EVAL_RUN_ID" "\$OSWORLD_EVAL_ATTEMPT" "\${1:-}" \
    >"\$OSWORLD_EVAL_ATTEMPT_DIR/payload.txt"
  if [[ "\${IGNORE_SIGNALS:-0}" == 1 ]]; then trap '' TERM INT HUP; fi
  if [[ "\${COUNT_TERMS:-0}" == 1 ]]; then
    trap 'printf "TERM\n" >>"\$OSWORLD_EVAL_ATTEMPT_DIR/term.count"; exit 42' TERM
    while :; do sleep 1; done
  fi
  if [[ -n "\${TERM_EXIT_RC:-}" ]]; then
    trap 'exit "\$TERM_EXIT_RC"' TERM
    while :; do sleep 1; done
  fi
  if [[ "\${TERM_ZERO_WITH_LEAK:-0}" == 1 ]]; then
    bash -c 'trap "" TERM INT HUP; sleep 60' &
    trap 'exit 0' TERM
    while :; do sleep 1; done
  fi
  if [[ "\${NEWLINE_COMM_BG:-0}" == 1 || "\${NEWLINE_COMM_ACTIVE:-0}" == 1 ]]; then
    python3 -c 'import ctypes,signal,time; libc=ctypes.CDLL(None); libc.prctl(15, b"odd\nname", 0, 0, 0); signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN); time.sleep(60)' &
    printf '%s\n' "\$!" >"\$OSWORLD_EVAL_ATTEMPT_DIR/newline.pid"
    if [[ "\${NEWLINE_COMM_BG:-0}" == 1 ]]; then exit "\${PAYLOAD_RC:-0}"; fi
    sleep "\${PAYLOAD_SLEEP:-60}"
    exit "\${PAYLOAD_RC:-0}"
  fi
  if [[ "\${LEAK_BACKGROUND_IGNORE:-0}" == 1 ]]; then
    bash -c 'trap "" TERM INT HUP; sleep 60' &
    exit "\${PAYLOAD_RC:-0}"
  fi
  if [[ "\${LEAK_BACKGROUND:-0}" == 1 ]]; then
    sleep 60 &
    exit "\${PAYLOAD_RC:-7}"
  fi
  sleep "\${PAYLOAD_SLEEP:-0.5}"
  exit "\${PAYLOAD_RC:-0}"
}

case "\${1:-launch}" in
  __osworld_eval_payload) shift; payload "\$@" ;;
  launch) shift || true; osworld_eval_launch --run-id "\$RUN_ID" --run-root "\$RUN_ROOT" --workdir "$REPO_ROOT" -- "\$SELF" __osworld_eval_payload 'arg with spaces' ;;
  resume) shift; osworld_eval_launch --resume --run-id "\$RUN_ID" --run-root "\$RUN_ROOT" --workdir "$REPO_ROOT" -- "\$SELF" __osworld_eval_payload 'arg with spaces' ;;
  status) shift; osworld_eval_status --run-id "\$RUN_ID" --run-root "\$RUN_ROOT" "\$@" ;;
  wait) shift; osworld_eval_wait --run-id "\$RUN_ID" --run-root "\$RUN_ROOT" "\$@" ;;
  stop) shift; osworld_eval_stop --run-id "\$RUN_ID" --run-root "\$RUN_ROOT" "\$@" ;;
  *) echo unknown command >&2; exit 2 ;;
esac
BASH
chmod +x "$TMP_ROOT/derived.sh"

mkdir -p "$TMP_ROOT/invoke"
exec 7>"$TMP_ROOT/inherited-fd"
(
  cd "$TMP_ROOT/invoke"
  RUN_ID=success RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=2 ../derived.sh launch
)
exec 7>&-
success_dir="$TMP_ROOT/runs/success"
success_state=$(state_file "$success_dir")
pid=$(json_field "$success_state" supervisor_pid)
[[ "$pid" == "$(json_field "$success_state" supervisor_pgid)" ]]
[[ "$pid" == "$(json_field "$success_state" supervisor_sid)" ]]
[[ "$(ps -o ppid= -p "$pid" | tr -d ' ')" == 1 ]]
[[ "$(json_field "$success_state" status)" == running ]]
[[ ! -e "/proc/$pid/fd/7" ]]

# Concurrent launch requests for the same fresh ID must yield exactly one run.
for i in $(seq 1 20); do
  (
    set +e
    "$BASE" launch --run-id race --run-dir "$TMP_ROOT/runs/race" --workdir "$REPO_ROOT" \
      -- bash -c 'sleep 1' >"$TMP_ROOT/race.$i.out" 2>&1
    echo $? >"$TMP_ROOT/race.$i.rc"
  ) &
done
wait
successes=0
for file in "$TMP_ROOT"/race.*.rc; do [[ $(cat "$file") == 0 ]] && successes=$((successes + 1)); done
[[ $successes -eq 1 ]]
[[ $(cat "$TMP_ROOT/runs/race/current_attempt") == 1 ]]
"$BASE" wait --run-dir "$TMP_ROOT/runs/race" --timeout 15 --poll-interval 0.1 >/dev/null

set +e
RUN_ID=success RUN_ROOT="$TMP_ROOT/runs" "$TMP_ROOT/derived.sh" launch >/dev/null 2>&1
duplicate_rc=$?
set -e
[[ $duplicate_rc -ne 0 ]]
"$BASE" wait --run-dir "$success_dir" --timeout 15 --poll-interval 0.1 >/dev/null
success_state=$(state_file "$success_dir")
[[ "$(json_field "$success_state" status)" == completed ]]
[[ "$(json_field "$success_state" exit_code)" == 0 ]]
[[ -n "$(json_field "$success_state" finished_at)" ]]
grep -Fx 'arg=arg with spaces' "$(dirname "$success_state")/payload.txt" >/dev/null

# Canonical SELF handling makes a symlinked base or derived entrypoint fully
# manageable later through the real repository path.
ln -s "$BASE" "$TMP_ROOT/base-link"
"$TMP_ROOT/base-link" launch --run-id base-symlink --run-root "$TMP_ROOT/runs" \
  --workdir "$REPO_ROOT" -- bash -c 'sleep 0.2'
"$BASE" wait --run-id base-symlink --run-root "$TMP_ROOT/runs" --timeout 10 --poll-interval 0.1 >/dev/null
mkdir -p "$TMP_ROOT/alias"
ln -s ../derived.sh "$TMP_ROOT/alias/derived-link"
RUN_ID=derived-symlink RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=0.2 "$TMP_ROOT/alias/derived-link" launch
"$BASE" wait --run-id derived-symlink --run-root "$TMP_ROOT/runs" --timeout 10 --poll-interval 0.1 >/dev/null

# Resume is fail-closed and only accepts the same failed/interrupted run.
set +e
"$BASE" launch --resume --run-id nonexistent --run-root "$TMP_ROOT/runs" -- bash -c true >/dev/null 2>&1
nonexistent_resume_rc=$?
"$BASE" launch --resume --run-id wrong-id --run-dir "$success_dir" -- bash -c true >/dev/null 2>&1
mismatch_resume_rc=$?
"$BASE" launch --resume --run-id success --run-dir "$success_dir" -- bash -c true >/dev/null 2>&1
completed_resume_rc=$?
set -e
[[ $nonexistent_resume_rc -ne 0 && $mismatch_resume_rc -ne 0 && $completed_resume_rc -ne 0 ]]

# Locators are unambiguous: supplying both must fail without signaling either
# the directory target or the named run.
RUN_ID=locator RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 "$TMP_ROOT/derived.sh" launch
locator_state=$(state_file "$TMP_ROOT/runs/locator")
locator_pid=$(json_field "$locator_state" supervisor_pid)
set +e
"$BASE" stop --run-dir "$TMP_ROOT/runs/locator" --run-id not-locator --grace-seconds 0 >/dev/null 2>&1
locator_stop_rc=$?
set -e
[[ $locator_stop_rc -ne 0 ]]
kill -0 "$locator_pid"
"$BASE" stop --run-id locator --run-root "$TMP_ROOT/runs" --grace-seconds 5 >/dev/null

# Corrupt terminal results/identity never become success or resumable state.
RUN_ID=invalid-exit RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=7 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-id invalid-exit --run-root "$TMP_ROOT/runs" --timeout 10 --poll-interval 0.1 >/dev/null
set -e
invalid_exit_state=$(state_file "$TMP_ROOT/runs/invalid-exit")
python3 - "$invalid_exit_state" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); d['exit_code']=0
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
set +e
"$BASE" wait --run-id invalid-exit --run-root "$TMP_ROOT/runs" --poll-interval 0.1 >/dev/null 2>&1
invalid_exit_wait_rc=$?
RUN_ID=invalid-exit RUN_ROOT="$TMP_ROOT/runs" "$TMP_ROOT/derived.sh" resume >/dev/null 2>&1
invalid_exit_resume_rc=$?
set -e
[[ $invalid_exit_wait_rc -eq 70 && $invalid_exit_resume_rc -ne 0 ]]

RUN_ID=invalid-identity RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=7 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-id invalid-identity --run-root "$TMP_ROOT/runs" --timeout 10 --poll-interval 0.1 >/dev/null
set -e
invalid_identity_state=$(state_file "$TMP_ROOT/runs/invalid-identity")
python3 - "$invalid_identity_state" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); d['status']='leaked'; d['supervisor_pgid']=None; d['supervisor_sid']=None
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
invalid_identity_status=$("$BASE" status --run-id invalid-identity --run-root "$TMP_ROOT/runs" --json)
python3 -c 'import json,sys; assert json.load(sys.stdin)["status"]=="identity_invalid"' <<<"$invalid_identity_status"
set +e
"$BASE" stop --run-id invalid-identity --run-root "$TMP_ROOT/runs" >/dev/null 2>&1
invalid_identity_stop_rc=$?
RUN_ID=invalid-identity RUN_ROOT="$TMP_ROOT/runs" "$TMP_ROOT/derived.sh" resume >/dev/null 2>&1
invalid_identity_resume_rc=$?
set -e
[[ $invalid_identity_stop_rc -ne 0 && $invalid_identity_resume_rc -ne 0 ]]

# wait returns from the exact terminal snapshot it validated, even if state is
# atomically replaced before rendering/return-code selection.
RUN_ID=wait-swap RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=7 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-id wait-swap --run-root "$TMP_ROOT/runs" --timeout 10 --poll-interval 0.1 >/dev/null
set -e
wait_swap_state=$(state_file "$TMP_ROOT/runs/wait-swap")
(
  set +e
  OSWORLD_EVAL_TEST_WAIT_VALIDATED_MARKER="$TMP_ROOT/wait-swap.validated" \
  OSWORLD_EVAL_TEST_WAIT_VALIDATED_DELAY=1 \
    "$BASE" wait --run-id wait-swap --run-root "$TMP_ROOT/runs" --json \
      >"$TMP_ROOT/wait-swap.out" 2>"$TMP_ROOT/wait-swap.err"
  echo $? >"$TMP_ROOT/wait-swap.rc"
) &
wait_swap_job=$!
for _ in $(seq 1 1000); do [[ -f "$TMP_ROOT/wait-swap.validated" ]] && break; sleep 0.01; done
[[ -f "$TMP_ROOT/wait-swap.validated" ]]
python3 - "$wait_swap_state" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); d['status']='completed'; d['exit_code']=0
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
wait "$wait_swap_job"
[[ $(cat "$TMP_ROOT/wait-swap.rc") -eq 70 ]]

# resume freezes the validated terminal digest and refuses a completed/0 swap
# before attempt allocation.
RUN_ID=resume-swap RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=7 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-id resume-swap --run-root "$TMP_ROOT/runs" --timeout 10 --poll-interval 0.1 >/dev/null
set -e
resume_swap_state=$(state_file "$TMP_ROOT/runs/resume-swap")
(
  set +e
  RUN_ID=resume-swap RUN_ROOT="$TMP_ROOT/runs" \
  OSWORLD_EVAL_TEST_RESUME_CLAIM_MARKER="$TMP_ROOT/resume-swap.claimed" \
  OSWORLD_EVAL_TEST_RESUME_CLAIM_DELAY=1 \
    "$TMP_ROOT/derived.sh" resume >"$TMP_ROOT/resume-swap.out" 2>&1
  echo $? >"$TMP_ROOT/resume-swap.rc"
) &
resume_swap_job=$!
for _ in $(seq 1 1000); do [[ -f "$TMP_ROOT/resume-swap.claimed" ]] && break; sleep 0.01; done
[[ -f "$TMP_ROOT/resume-swap.claimed" ]]
python3 - "$resume_swap_state" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); d['status']='completed'; d['exit_code']=0
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
wait "$resume_swap_job"
[[ $(cat "$TMP_ROOT/resume-swap.rc") -ne 0 ]]
[[ $(cat "$TMP_ROOT/runs/resume-swap/current_attempt") == 1 ]]
[[ ! -e "$TMP_ROOT/runs/resume-swap/attempts/000002" ]]
[[ ! -e "$TMP_ROOT/runs/resume-swap/resume.claim.json" ]]

RUN_ID=failure RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=7 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-dir "$TMP_ROOT/runs/failure" --timeout 15 --poll-interval 0.1 >/dev/null
failure_wait_rc=$?
set -e
[[ $failure_wait_rc -eq 7 ]]
RUN_ID=failure RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=0 "$TMP_ROOT/derived.sh" resume
[[ ! -e "$TMP_ROOT/runs/failure/resume.claim.json" ]]
"$BASE" wait --run-dir "$TMP_ROOT/runs/failure" --timeout 15 --poll-interval 0.1 >/dev/null
[[ $(cat "$TMP_ROOT/runs/failure/current_attempt") == 2 ]]

# A payload that backgrounds work cannot publish terminal state until the old
# process group is drained; resume must never overlap the background process.
RUN_ID=background RUN_ROOT="$TMP_ROOT/runs" LEAK_BACKGROUND=1 PAYLOAD_RC=7 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-dir "$TMP_ROOT/runs/background" --timeout 20 --poll-interval 0.1 >/dev/null
background_rc=$?
set -e
[[ $background_rc -eq 7 ]]
background_state=$(state_file "$TMP_ROOT/runs/background")
background_pgid=$(json_field "$background_state" supervisor_pgid)
! live_process_group_has_members "$background_pgid"
RUN_ID=background RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=0 "$TMP_ROOT/derived.sh" resume
"$BASE" wait --run-dir "$TMP_ROOT/runs/background" --timeout 15 --poll-interval 0.1 >/dev/null

# Exit 0 with background work is a lifecycle violation, never completed.
RUN_ID=background-zero RUN_ROOT="$TMP_ROOT/runs" LEAK_BACKGROUND=1 PAYLOAD_RC=0 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-dir "$TMP_ROOT/runs/background-zero" --timeout 20 --poll-interval 0.1 >/dev/null
background_zero_rc=$?
set -e
[[ $background_zero_rc -eq 70 ]]
background_zero_state=$(state_file "$TMP_ROOT/runs/background-zero")
[[ "$(json_field "$background_zero_state" status)" == failed ]]
[[ "$(json_field "$background_zero_state" lifecycle_violation)" == true ]]
[[ "$(json_field "$background_zero_state" payload_exit_code)" == 0 ]]

# The same remains a failure when cleanup requires KILL.
RUN_ID=background-kill RUN_ROOT="$TMP_ROOT/runs" LEAK_BACKGROUND_IGNORE=1 PAYLOAD_RC=0 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-dir "$TMP_ROOT/runs/background-kill" --timeout 20 --poll-interval 0.1 >/dev/null
background_kill_rc=$?
set -e
[[ $background_kill_rc -eq 70 ]]
background_kill_state=$(state_file "$TMP_ROOT/runs/background-kill")
[[ "$(json_field "$background_kill_state" status)" == failed ]]
[[ "$(json_field "$background_kill_state" forced_kill)" == true ]]

# /proc/PID/stat parsing must handle a legal newline inside comm. Such a child
# is still detected, cleaned, and blocks false completed/overlapping resume.
RUN_ID=newline-zero RUN_ROOT="$TMP_ROOT/runs" NEWLINE_COMM_BG=1 PAYLOAD_RC=0 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-id newline-zero --run-root "$TMP_ROOT/runs" --timeout 20 --poll-interval 0.1 >/dev/null
newline_zero_rc=$?
set -e
[[ $newline_zero_rc -eq 70 ]]
newline_zero_state=$(state_file "$TMP_ROOT/runs/newline-zero")
newline_zero_pid=$(cat "$(dirname "$newline_zero_state")/newline.pid")
[[ "$(json_field "$newline_zero_state" status)" == failed ]]
[[ "$(json_field "$newline_zero_state" lifecycle_violation)" == true ]]
! kill -0 "$newline_zero_pid" 2>/dev/null

RUN_ID=newline-failed RUN_ROOT="$TMP_ROOT/runs" NEWLINE_COMM_BG=1 PAYLOAD_RC=7 "$TMP_ROOT/derived.sh" launch
set +e
"$BASE" wait --run-id newline-failed --run-root "$TMP_ROOT/runs" --timeout 20 --poll-interval 0.1 >/dev/null
newline_failed_rc=$?
set -e
[[ $newline_failed_rc -eq 7 ]]
newline_failed_state=$(state_file "$TMP_ROOT/runs/newline-failed")
newline_failed_pid=$(cat "$(dirname "$newline_failed_state")/newline.pid")
! kill -0 "$newline_failed_pid" 2>/dev/null
RUN_ID=newline-failed RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=0 "$TMP_ROOT/derived.sh" resume
"$BASE" wait --run-id newline-failed --run-root "$TMP_ROOT/runs" --timeout 15 --poll-interval 0.1 >/dev/null

RUN_ID=newline-stop RUN_ROOT="$TMP_ROOT/runs" NEWLINE_COMM_ACTIVE=1 "$TMP_ROOT/derived.sh" launch
newline_stop_state=$(state_file "$TMP_ROOT/runs/newline-stop")
newline_stop_pid_file="$(dirname "$newline_stop_state")/newline.pid"
wait_for_nonempty_file "$newline_stop_pid_file"
newline_stop_pid=$(cat "$newline_stop_pid_file")
"$BASE" stop --run-id newline-stop --run-root "$TMP_ROOT/runs" --grace-seconds 1 >/dev/null
! kill -0 "$newline_stop_pid" 2>/dev/null
newline_stop_state=$(state_file "$TMP_ROOT/runs/newline-stop")
[[ "$(json_field "$newline_stop_state" status)" == interrupted ]]

# If only the supervisor is SIGKILLed, the launcher must not trust an orphaned
# numeric PGID/SID. It fails closed until an operator removes the exact PIDs.
RUN_ID=orphan RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 "$TMP_ROOT/derived.sh" launch
orphan_state=$(state_file "$TMP_ROOT/runs/orphan")
orphan_pid=$(json_field "$orphan_state" supervisor_pid)
orphan_pgid=$(json_field "$orphan_state" supervisor_pgid)
kill -KILL "$orphan_pid"
sleep 0.3
live_process_group_has_members "$orphan_pgid"
set +e
"$BASE" stop --run-dir "$TMP_ROOT/runs/orphan" --grace-seconds 1 >/dev/null 2>&1
orphan_stop_rc=$?
set -e
[[ $orphan_stop_rc -ne 0 ]]
while read -r orphan_member; do
  [[ "$orphan_member" =~ ^[0-9]+$ ]] && kill -KILL "$orphan_member" 2>/dev/null || true
done < <(ps -eo pid=,stat=,pgid=,sid= | awk -v g="$orphan_pgid" '$2 !~ /^Z/ && $3==g && $4==g {print $1}')
for _ in $(seq 1 50); do
  live_process_group_has_members "$orphan_pgid" || break
  sleep 0.1
done
! live_process_group_has_members "$orphan_pgid"
"$BASE" stop --run-dir "$TMP_ROOT/runs/orphan" --grace-seconds 1 >/dev/null
orphan_state=$(state_file "$TMP_ROOT/runs/orphan")
[[ "$(json_field "$orphan_state" status)" == interrupted ]]
RUN_ID=orphan RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_RC=0 "$TMP_ROOT/derived.sh" resume
"$BASE" wait --run-dir "$TMP_ROOT/runs/orphan" --timeout 15 --poll-interval 0.1 >/dev/null

# Launch does not report success when payload exec itself fails.
set +e
"$BASE" launch --run-id no-exec --run-root "$TMP_ROOT/runs" -- /definitely/not/a/command >/dev/null 2>&1
no_exec_rc=$?
set -e
[[ $no_exec_rc -ne 0 ]]

# Normal TERM reaches a reliable interrupted terminal state.
RUN_ID=stopped RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 "$TMP_ROOT/derived.sh" launch
"$BASE" stop --run-dir "$TMP_ROOT/runs/stopped" --grace-seconds 5 >/dev/null
stopped_state=$(state_file "$TMP_ROOT/runs/stopped")
[[ "$(json_field "$stopped_state" status)" == interrupted ]]
[[ "$(json_field "$stopped_state" exit_code)" == 143 ]]

# A payload that handles TERM and exits 0 is still an interrupted control-plane
# result; wait must never report success.
RUN_ID=term-zero RUN_ROOT="$TMP_ROOT/runs" TERM_EXIT_RC=0 "$TMP_ROOT/derived.sh" launch
"$BASE" stop --run-dir "$TMP_ROOT/runs/term-zero" --grace-seconds 5 >/dev/null
term_zero_state=$(state_file "$TMP_ROOT/runs/term-zero")
[[ "$(json_field "$term_zero_state" status)" == interrupted ]]
[[ "$(json_field "$term_zero_state" payload_exit_code)" == 0 ]]
[[ "$(json_field "$term_zero_state" exit_code)" == 143 ]]
set +e
"$BASE" wait --run-dir "$TMP_ROOT/runs/term-zero" --poll-interval 0.1 >/dev/null
term_zero_wait_rc=$?
set -e
[[ $term_zero_wait_rc -eq 143 ]]

# The stop intent is committed after all pidfds bind and before the supervisor
# is signaled. Delaying the remaining member signals cannot produce completed/0.
RUN_ID=term-delay RUN_ROOT="$TMP_ROOT/runs" TERM_EXIT_RC=0 "$TMP_ROOT/derived.sh" launch
OSWORLD_EVAL_TEST_SIGNAL_DELAY_AFTER_ANCHOR=1 \
  "$BASE" stop --run-id term-delay --run-root "$TMP_ROOT/runs" --grace-seconds 5 >/dev/null
term_delay_state=$(state_file "$TMP_ROOT/runs/term-delay")
[[ "$(json_field "$term_delay_state" status)" == interrupted ]]
[[ "$(json_field "$term_delay_state" payload_exit_code)" == 0 ]]
[[ "$(json_field "$term_delay_state" exit_code)" == 143 ]]

# Anchor pidfd binding failure is fail-closed: no marker and no process signal.
RUN_ID=pidfd-fail RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 "$TMP_ROOT/derived.sh" launch
pidfd_fail_state=$(state_file "$TMP_ROOT/runs/pidfd-fail")
pidfd_fail_pid=$(json_field "$pidfd_fail_state" supervisor_pid)
pidfd_fail_child=$(json_field "$pidfd_fail_state" child_pid)
set +e
OSWORLD_EVAL_TEST_FAIL_ANCHOR_PIDFD=1 \
  "$BASE" stop --run-id pidfd-fail --run-root "$TMP_ROOT/runs" --grace-seconds 0 >/dev/null 2>&1
pidfd_fail_rc=$?
set -e
[[ $pidfd_fail_rc -ne 0 ]]
[[ ! -e "$(dirname "$pidfd_fail_state")/stop.group_signal" ]]
kill -0 "$pidfd_fail_pid"
kill -0 "$pidfd_fail_child"
"$BASE" stop --run-id pidfd-fail --run-root "$TMP_ROOT/runs" --grace-seconds 5 >/dev/null

# Exit 127 is a real payload result, not Bash wait's "already reaped" sentinel.
RUN_ID=term-127 RUN_ROOT="$TMP_ROOT/runs" TERM_EXIT_RC=127 "$TMP_ROOT/derived.sh" launch
"$BASE" stop --run-dir "$TMP_ROOT/runs/term-127" --grace-seconds 5 >/dev/null
term_127_state=$(state_file "$TMP_ROOT/runs/term-127")
[[ "$(json_field "$term_127_state" status)" == interrupted ]]
[[ "$(json_field "$term_127_state" payload_exit_code)" == 127 ]]
[[ "$(json_field "$term_127_state" exit_code)" == 127 ]]

# If forced cleanup kills the supervisor after the payload already recorded 0,
# preserve that payload result while the control-plane result remains 137.
RUN_ID=forced-payload-result RUN_ROOT="$TMP_ROOT/runs" TERM_ZERO_WITH_LEAK=1 "$TMP_ROOT/derived.sh" launch
"$BASE" stop --run-id forced-payload-result --run-root "$TMP_ROOT/runs" --grace-seconds 1 >/dev/null
forced_payload_state=$(state_file "$TMP_ROOT/runs/forced-payload-result")
[[ "$(json_field "$forced_payload_state" status)" == interrupted ]]
[[ "$(json_field "$forced_payload_state" exit_code)" == 137 ]]
[[ "$(json_field "$forced_payload_state" payload_exit_code)" == 0 ]]

# Group stop sends exactly one TERM to the payload handler.
RUN_ID=one-term RUN_ROOT="$TMP_ROOT/runs" COUNT_TERMS=1 "$TMP_ROOT/derived.sh" launch
"$BASE" stop --run-dir "$TMP_ROOT/runs/one-term" --grace-seconds 5 >/dev/null
one_term_state=$(state_file "$TMP_ROOT/runs/one-term")
[[ "$(json_field "$one_term_state" status)" == interrupted ]]
[[ "$(json_field "$one_term_state" exit_code)" == 42 ]]
[[ $(wc -l <"$(dirname "$one_term_state")/term.count") == 1 ]]

# A TERM-resistant payload is KILLed as a whole process group and recorded.
RUN_ID=resistant RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 IGNORE_SIGNALS=1 "$TMP_ROOT/derived.sh" launch
resistant_state=$(state_file "$TMP_ROOT/runs/resistant")
resistant_pgid=$(json_field "$resistant_state" supervisor_pgid)
"$BASE" stop --run-dir "$TMP_ROOT/runs/resistant" --grace-seconds 1 >/dev/null
resistant_state=$(state_file "$TMP_ROOT/runs/resistant")
[[ "$(json_field "$resistant_state" status)" == interrupted ]]
[[ "$(json_field "$resistant_state" forced_kill)" == true ]]
[[ "$(json_field "$resistant_state" exit_code)" == 137 ]]
! live_process_group_has_members "$resistant_pgid"

# Tampered PGID metadata must fail closed without killing either process group.
RUN_ID=tamper RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 "$TMP_ROOT/derived.sh" launch
tamper_state=$(state_file "$TMP_ROOT/runs/tamper")
real_pgid=$(json_field "$tamper_state" supervisor_pgid)
setsid bash -c 'trap "" TERM; sleep 60' &
UNRELATED_PGID=$!
sleep 0.2
python3 - "$tamper_state" "$UNRELATED_PGID" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); d['supervisor_pgid']=int(sys.argv[2]); d['supervisor_sid']=int(sys.argv[2])
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
set +e
"$BASE" stop --run-dir "$TMP_ROOT/runs/tamper" --grace-seconds 1 >/dev/null 2>&1
tamper_stop_rc=$?
timeout 3 "$BASE" wait --run-dir "$TMP_ROOT/runs/tamper" --timeout 1 --poll-interval 0.1 >/dev/null 2>&1
tamper_wait_rc=$?
set -e
[[ $tamper_stop_rc -ne 0 ]]
[[ $tamper_wait_rc -eq 124 ]]
kill -0 "$UNRELATED_PGID"
kill -0 "$(json_field "$tamper_state" supervisor_pid)"
python3 - "$tamper_state" "$real_pgid" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); d['supervisor_pgid']=int(sys.argv[2]); d['supervisor_sid']=int(sys.argv[2])
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
"$BASE" stop --run-dir "$TMP_ROOT/runs/tamper" --grace-seconds 5 >/dev/null
kill -KILL -- "-$UNRELATED_PGID" 2>/dev/null || true
UNRELATED_PGID=''

# Replacing state after identity validation must not redirect the later KILL or
# publish a false terminal result for the tampered identity.
RUN_ID=state-swap RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 IGNORE_SIGNALS=1 "$TMP_ROOT/derived.sh" launch
state_swap_state=$(state_file "$TMP_ROOT/runs/state-swap")
state_swap_pgid=$(json_field "$state_swap_state" supervisor_pgid)
state_swap_events="$(dirname "$state_swap_state")/events.tsv"
setsid bash -c 'trap "" TERM; sleep 60 & wait' &
UNRELATED_PGID=$!
sleep 0.2
(
  set +e
  "$BASE" stop --run-id state-swap --run-root "$TMP_ROOT/runs" --grace-seconds 2 >/dev/null 2>&1
  echo $? >"$TMP_ROOT/state-swap.stop.rc"
) &
state_swap_stop_job=$!
for _ in $(seq 1 1000); do
  grep -q $'\tstop-requested\t' "$state_swap_events" 2>/dev/null && break
  sleep 0.01
done
grep -q $'\tstop-requested\t' "$state_swap_events"
python3 - "$state_swap_state" "$UNRELATED_PGID" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); reused=int(sys.argv[2])
d['supervisor_pid']=reused; d['supervisor_pgid']=reused; d['supervisor_sid']=reused
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
wait "$state_swap_stop_job"
[[ $(cat "$TMP_ROOT/state-swap.stop.rc") -ne 0 ]]
kill -0 "$UNRELATED_PGID"
! live_process_group_has_members "$state_swap_pgid"
kill -KILL -- "-$UNRELATED_PGID" 2>/dev/null || true
UNRELATED_PGID=''

# The final stop state update is compare-and-swap guarded. Replacing state after
# the post-stop identity check cannot publish a terminal result for that new
# unrelated identity.
RUN_ID=stop-cas RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 IGNORE_SIGNALS=1 "$TMP_ROOT/derived.sh" launch
stop_cas_state=$(state_file "$TMP_ROOT/runs/stop-cas")
stop_cas_pgid=$(json_field "$stop_cas_state" supervisor_pgid)
setsid bash -c 'trap "" TERM; sleep 60 & wait' &
UNRELATED_PGID=$!
sleep 0.2
(
  set +e
  OSWORLD_EVAL_TEST_STOP_POSTCHECK_MARKER="$TMP_ROOT/stop-cas.validated" \
  OSWORLD_EVAL_TEST_STOP_POSTCHECK_DELAY=1 \
    "$BASE" stop --run-id stop-cas --run-root "$TMP_ROOT/runs" --grace-seconds 1 >/dev/null 2>&1
  echo $? >"$TMP_ROOT/stop-cas.rc"
) &
stop_cas_job=$!
for _ in $(seq 1 3000); do [[ -f "$TMP_ROOT/stop-cas.validated" ]] && break; sleep 0.01; done
[[ -f "$TMP_ROOT/stop-cas.validated" ]]
python3 - "$stop_cas_state" "$UNRELATED_PGID" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); reused=int(sys.argv[2])
d['supervisor_pid']=reused; d['supervisor_pgid']=reused; d['supervisor_sid']=reused
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
wait "$stop_cas_job"
[[ $(cat "$TMP_ROOT/stop-cas.rc") -ne 0 ]]
kill -0 "$UNRELATED_PGID"
! live_process_group_has_members "$stop_cas_pgid"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["supervisor_pid"]==int(sys.argv[2]) and d["status"]!="interrupted"' "$stop_cas_state" "$UNRELATED_PGID"
kill -KILL -- "-$UNRELATED_PGID" 2>/dev/null || true
UNRELATED_PGID=''

# A same-identity completed/0 replacement after an explicit stop is never
# accepted as the stop result.
RUN_ID=stop-completed-swap RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 IGNORE_SIGNALS=1 "$TMP_ROOT/derived.sh" launch
stop_completed_state=$(state_file "$TMP_ROOT/runs/stop-completed-swap")
(
  set +e
  OSWORLD_EVAL_TEST_STOP_POSTCHECK_MARKER="$TMP_ROOT/stop-completed.validated" \
  OSWORLD_EVAL_TEST_STOP_POSTCHECK_DELAY=1 \
    "$BASE" stop --run-id stop-completed-swap --run-root "$TMP_ROOT/runs" --grace-seconds 1 >/dev/null 2>&1
  echo $? >"$TMP_ROOT/stop-completed.rc"
) &
stop_completed_job=$!
for _ in $(seq 1 3000); do [[ -f "$TMP_ROOT/stop-completed.validated" ]] && break; sleep 0.01; done
[[ -f "$TMP_ROOT/stop-completed.validated" ]]
python3 - "$stop_completed_state" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); d['status']='completed'; d['exit_code']=0
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
wait "$stop_completed_job"
[[ $(cat "$TMP_ROOT/stop-completed.rc") -ne 0 ]]
[[ "$(json_field "$stop_completed_state" status)" == completed ]]

# Even if the replacement session leader has already exited, its surviving
# child must never be mistaken for a cleanable orphan/leak of the old run.
leader_child_file="$TMP_ROOT/reused-leader-child"
setsid bash -c 'trap "" HUP; sleep 60 & echo $! >"$1"; disown; exit 0' _ "$leader_child_file" &
UNRELATED_PGID=$!
wait "$UNRELATED_PGID"
for _ in $(seq 1 50); do [[ -s "$leader_child_file" ]] && break; sleep 0.1; done
unrelated_child=$(cat "$leader_child_file")
pid_is_absent_or_zombie "$UNRELATED_PGID"
kill -0 "$unrelated_child"
python3 - "$success_state" "$UNRELATED_PGID" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); reused=int(sys.argv[2])
d['supervisor_pid']=reused; d['supervisor_pgid']=reused; d['supervisor_sid']=reused
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
leader_gone_status=$("$BASE" status --run-dir "$success_dir" --json)
python3 -c 'import json,sys; assert json.load(sys.stdin)["status"]=="leaked"' <<<"$leader_gone_status"
set +e
"$BASE" stop --run-dir "$success_dir" --grace-seconds 0 >/dev/null 2>&1
leader_gone_stop_rc=$?
set -e
[[ $leader_gone_stop_rc -ne 0 ]]
kill -0 "$unrelated_child"
kill -KILL "$unrelated_child" 2>/dev/null || true
UNRELATED_PGID=''

# A reused numeric PID/PGID/SID must be reported stale and never signaled.
setsid bash -c 'trap "" TERM; sleep 60 & wait' &
UNRELATED_PGID=$!
sleep 0.2
python3 - "$success_state" "$UNRELATED_PGID" <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p)); reused=int(sys.argv[2])
d['supervisor_pid']=reused; d['supervisor_pgid']=reused; d['supervisor_sid']=reused
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d)+'\n'); os.replace(t,p)
PY
stale_status=$("$BASE" status --run-dir "$success_dir" --json)
python3 -c 'import json,sys; assert json.load(sys.stdin)["status"]=="stale_identity"' <<<"$stale_status"
set +e
"$BASE" stop --run-dir "$success_dir" --grace-seconds 1 >/dev/null 2>&1
stale_stop_rc=$?
set -e
[[ $stale_stop_rc -ne 0 ]]
kill -0 "$UNRELATED_PGID"
kill -KILL -- "-$UNRELATED_PGID" 2>/dev/null || true
UNRELATED_PGID=''

# Status must not follow/truncate a malicious run.lock symlink.
RUN_ID=symlink RUN_ROOT="$TMP_ROOT/runs" PAYLOAD_SLEEP=60 "$TMP_ROOT/derived.sh" launch
symlink_dir="$TMP_ROOT/runs/symlink"
mv "$symlink_dir/run.lock" "$symlink_dir/run.lock.real"
printf 'do-not-truncate' >"$TMP_ROOT/target"
ln -s "$TMP_ROOT/target" "$symlink_dir/run.lock"
set +e
"$BASE" status --run-dir "$symlink_dir" >/dev/null 2>&1
symlink_status_rc=$?
set -e
[[ $symlink_status_rc -ne 0 ]]
[[ "$(cat "$TMP_ROOT/target")" == do-not-truncate ]]
rm "$symlink_dir/run.lock"
mv "$symlink_dir/run.lock.real" "$symlink_dir/run.lock"
"$BASE" stop --run-dir "$symlink_dir" --grace-seconds 5 >/dev/null

set +e
"$BASE" wait --run-dir "$success_dir" --poll-interval 0 >/dev/null 2>&1
zero_poll_rc=$?
set -e
[[ $zero_poll_rc -ne 0 ]]

echo "run_osworld_eval launcher tests passed"
