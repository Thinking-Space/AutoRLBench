#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UPLOADER="$REPO_ROOT/scripts/polar/upload_osworld_rollout_artifacts.sh"
TMP_ROOT=$(mktemp -d /tmp/osworld-rollout-upload-test.XXXXXX)
trap 'rm -rf -- "$TMP_ROOT"' EXIT

mkdir -p "$TMP_ROOT/bin" "$TMP_ROOT/source/task_batch-001/nested" \
  "$TMP_ROOT/source/task_batch-002" "$TMP_ROOT/source/task_other-001"
printf 'one\n' >"$TMP_ROOT/source/task_batch-001/a.json"
printf 'two-two\n' >"$TMP_ROOT/source/task_batch-001/nested/b.json"
printf 'three\n' >"$TMP_ROOT/source/task_batch-002/c.json"
printf 'must-not-upload\n' >"$TMP_ROOT/source/task_other-001/ignored.json"
printf 'supersecret-sas-token\n' >"$TMP_ROOT/write.sas"
chmod 600 "$TMP_ROOT/write.sas"

cat >"$TMP_ROOT/bin/azcopy" <<'BASH'
#!/usr/bin/env bash
set -Eeuo pipefail
if [[ ${1:-} == --version ]]; then
  echo 'azcopy version fake-test'
  exit 0
fi
command=${1:?}; shift
remote=${FAKE_AZCOPY_REMOTE:-"$(cd -- "$(dirname -- "$0")/.." && pwd)/remote"}
case "$command" in
  copy)
    source=${1:?}; destination=${2:?}; shift 2
    include=""
    for arg in "$@"; do
      case "$arg" in --include-path=*) include=${arg#*=} ;; esac
    done
    mkdir -p "$remote"
    if [[ "$source" == */\* ]]; then
      root=${source%/*}
      IFS=';' read -r -a paths <<<"$include"
      for path in "${paths[@]}"; do
        [[ -d "$root/$path" ]] || { echo "missing include path: $path" >&2; exit 2; }
        cp -a -- "$root/$path" "$remote/"
      done
    else
      destination=${destination%%\?*}
      cp -a -- "$source" "$remote/$(basename -- "$destination")"
    fi
    echo 'Job 00000000-0000-0000-0000-000000000000 summary'
    echo 'Final Job Status: Completed'
    ;;
  list)
    find "$remote" -type f -printf '%P\t%s\n' | sort | \
      awk -F '\t' '{print $1 "; Content Length: " $2}'
    ;;
  *) echo "unsupported fake azcopy command: $command" >&2; exit 2 ;;
esac
BASH
chmod +x "$TMP_ROOT/bin/azcopy"

export PATH="$TMP_ROOT/bin:$PATH"
export FAKE_AZCOPY_REMOTE="$TMP_ROOT/remote"

plan=$(
  "$UPLOADER" plan --batch-id batch --source-root "$TMP_ROOT/source" \
    --host-label cpu-test --blob-prefix test/run --expected-task-dirs 2
)
python3 - "$plan" <<'PY'
import json, sys
d=json.loads(sys.argv[1])
assert d['task_directories'] == 2
assert d['source_files'] == 3
assert d['source_bytes'] == 4 + 8 + 6
assert d['destination'].endswith('/test/run/cpu-test')
PY

"$UPLOADER" run --batch-id batch --source-root "$TMP_ROOT/source" \
  --host-label cpu-test --blob-prefix test/run --expected-task-dirs 2 \
  --sas-file "$TMP_ROOT/write.sas" --state-root "$TMP_ROOT/state"

state_dir=$(find "$TMP_ROOT/state" -mindepth 1 -maxdepth 1 -type d -print -quit)
[[ -n "$state_dir" ]]
[[ $(cat "$state_dir/upload.rc") == 0 ]]
[[ -s "$state_dir/upload.done" ]]
python3 - "$state_dir/verification.json" "$state_dir/upload_manifest.json" <<'PY'
import json, sys
verification=json.load(open(sys.argv[1]))
manifest=json.load(open(sys.argv[2]))
assert verification == {
    'pass': True,
    'remote_files': 4,
    'remote_bytes': 18 + __import__('os').path.getsize(sys.argv[2]),
    'expected_files': 4,
    'expected_bytes': 18 + __import__('os').path.getsize(sys.argv[2]),
}
assert manifest['task_directory_count'] == 2
assert manifest['source_files'] == 3
assert manifest['task_directories'] == ['task_batch-001', 'task_batch-002']
PY

[[ -f "$TMP_ROOT/remote/task_batch-001/a.json" ]]
[[ -f "$TMP_ROOT/remote/task_batch-001/nested/b.json" ]]
[[ -f "$TMP_ROOT/remote/task_batch-002/c.json" ]]
[[ -f "$TMP_ROOT/remote/_upload_manifest.json" ]]
[[ ! -e "$TMP_ROOT/remote/task_other-001" ]]
! grep -R -F 'supersecret-sas-token' "$state_dir"

set +e
"$UPLOADER" plan --batch-id batch --source-root "$TMP_ROOT/source" \
  --host-label cpu-test --expected-task-dirs 3 >"$TMP_ROOT/negative.out" 2>&1
rc=$?
set -e
[[ $rc -ne 0 ]]
grep -Fq 'task directory count mismatch' "$TMP_ROOT/negative.out"

rm -rf "$TMP_ROOT/remote"
tmux_session="osw_upload_test_$$"
"$UPLOADER" launch --batch-id batch --source-root "$TMP_ROOT/source" \
  --host-label cpu-test --blob-prefix test/launch --expected-task-dirs 2 \
  --sas-file "$TMP_ROOT/write.sas" --state-root "$TMP_ROOT/state-launch" \
  --tmux-session "$tmux_session" >/dev/null
"$UPLOADER" wait --batch-id batch --source-root "$TMP_ROOT/source" \
  --host-label cpu-test --blob-prefix test/launch --state-root "$TMP_ROOT/state-launch" \
  --tmux-session "$tmux_session" >/dev/null
launch_state=$(find "$TMP_ROOT/state-launch" -mindepth 1 -maxdepth 1 -type d -print -quit)
[[ $(cat "$launch_state/upload.rc") == 0 ]]
[[ -s "$launch_state/upload.done" ]]
tmux kill-session -t "$tmux_session"

echo 'upload_osworld_rollout_artifacts tests passed'
