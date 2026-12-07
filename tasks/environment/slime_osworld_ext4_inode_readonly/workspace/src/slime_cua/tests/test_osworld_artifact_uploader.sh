#!/usr/bin/env bash
# Exercise scripts/polar/osworld_artifact_uploader.sh against a fake azcopy.
set -Eeuo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UPLOADER="$REPO_ROOT/scripts/polar/osworld_artifact_uploader.sh"
TMP_ROOT=$(mktemp -d /tmp/osworld-artifact-upload-test.XXXXXX)
trap 'rm -rf -- "$TMP_ROOT"' EXIT

STAGING="$TMP_ROOT/staging"
STATE="$TMP_ROOT/state"
mkdir -p "$TMP_ROOT/bin" "$STAGING"

# ---------------------------------------------------------------------------
# One staged session, shaped exactly like OSWorldRuntime._stage_artifacts_for_upload
# leaves it: payload/ plus a .ready sentinel.
# ---------------------------------------------------------------------------
stage_session() {
  local name=$1 session=$2 task=$3 batch=$4 fmt=${5:-JPEG}
  local dir="$STAGING/$name" payload="$STAGING/$name/payload"
  mkdir -p "$payload"
  python3 - "$payload" <<'PY'
import sys, zlib, struct
from pathlib import Path
payload = Path(sys.argv[1])

def png(path, value):
    # Minimal valid 2x2 PNG so PIL can actually decode and re-encode it.
    w = h = 2
    raw = b"".join(b"\x00" + bytes([value, value, value] * w) for _ in range(h))
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )

for i in range(3):
    png(payload / f"step_{i}.png", 10 * i)
(payload / "traj.jsonl").write_text(
    "".join(
        '{"step_num": %d, "screenshot_file": "step_%d.png", "response": "r%d"}\n'
        % (i, i, i)
        for i in range(3)
    ),
    encoding="utf-8",
)
(payload / "agent_summary.json").write_text('{"steps": 3}', encoding="utf-8")
(payload / "result.txt").write_text("1.0\n", encoding="utf-8")
PY
  python3 - "$STAGING/$name/.ready" "$session" "$task" "$batch" "$fmt" <<'PY'
import json, sys
out, session, task, batch, fmt = sys.argv[1:]
json.dump(
    {
        "schema_version": 1,
        "session_id": session,
        "task_id": task,
        "batch_id": batch,
        "osworld_task_id": "example-1",
        "host_label": "testhost",
        "staged_at": "2026-08-11T00:00:00+00:00",
        "end_reason": "model_done",
        "steps": 3,
        "score": 1.0,
        "source_files": 5,
        "source_bytes": 123,
        "image_output_format": fmt,
    },
    open(out, "w"),
)
PY
}

# ---------------------------------------------------------------------------
# Fake azcopy: mirrors copy into a local "remote" tree and lists it back in the
# machine-readable shape the uploader parses.
# ---------------------------------------------------------------------------
cat >"$TMP_ROOT/bin/azcopy" <<'BASH'
#!/usr/bin/env bash
set -Eeuo pipefail
if [[ ${1:-} == --version ]]; then echo 'azcopy version fake-test'; exit 0; fi
command=${1:?}; shift
remote=${FAKE_AZCOPY_REMOTE:?}
case "$command" in
  copy)
    source=${1:?}; destination=${2:?}
    destination=${destination%%\?*}
    suffix=${destination#*/projectfiverawdata/}
    target="$remote/$suffix"
    mkdir -p "$target"
    if [[ "$source" == */\* ]]; then
      cp -a -- ${source%/\*}/. "$target/"
    else
      cp -a -- "$source" "$target/"
    fi
    echo 'Final Job Status: Completed'
    ;;
  remove)
    destination=${1:?}; destination=${destination%%\?*}
    suffix=${destination#*/projectfiverawdata/}
    printf '%s\n' "$suffix" >>"${FAKE_AZCOPY_REMOVE_LOG:-/dev/null}"
    rm -rf -- "$remote/$suffix"
    echo 'Final Job Status: Completed'
    ;;
  list)
    destination=${1:?}; destination=${destination%%\?*}
    suffix=${destination#*/projectfiverawdata/}
    # Real azcopy emits log lines before the listing; the verifier must skip them.
    echo 'INFO: Authenticating to source using Azure AD'
    find "$remote/$suffix" -type f -printf '%P\t%s\n' 2>/dev/null | sort | \
      awk -F '\t' '{print $1 "; Content Length: " $2}'
    ;;
  *) echo "unsupported fake azcopy command: $command" >&2; exit 2 ;;
esac
BASH
chmod +x "$TMP_ROOT/bin/azcopy"
export PATH="$TMP_ROOT/bin:$PATH"
export FAKE_AZCOPY_REMOTE="$TMP_ROOT/remote"
export FAKE_AZCOPY_REMOVE_LOG="$TMP_ROOT/removes.log"
: >"$FAKE_AZCOPY_REMOVE_LOG"

printf 'fake-sas-token\n' >"$TMP_ROOT/write.sas"
chmod 600 "$TMP_ROOT/write.sas"

run_uploader() {
  "$UPLOADER" once \
    --staging-root "$STAGING" \
    --state-root "$STATE" \
    --host-label testhost \
    --sas-file "$TMP_ROOT/write.sas" \
    "$@"
}

# ---------------------------------------------------------------------------
# 1. Happy path: PNG -> JPEG, traj.jsonl rewritten, manifest present, staged copy removed
# ---------------------------------------------------------------------------
stage_session sess-a 'sk-polar-aaa' 'mybatch-01-chrome-aaa' 'mybatch'
run_uploader >"$TMP_ROOT/run1.log" 2>&1 || { cat "$TMP_ROOT/run1.log"; echo 'FAIL: uploader exited nonzero' >&2; exit 1; }

DEST="$TMP_ROOT/remote/tmp/osworld_session_artifacts/mybatch/testhost/mybatch-01-chrome-aaa/sk-polar-aaa"
[[ -d "$DEST" ]] || { cat "$TMP_ROOT/run1.log"; echo "FAIL: destination not created: $DEST" >&2; exit 1; }

if python3 -c "import PIL" 2>/dev/null; then
  for i in 0 1 2; do
    [[ -f "$DEST/step_$i.jpg" ]] || { echo "FAIL: step_$i.jpg missing" >&2; exit 1; }
    [[ -f "$DEST/step_$i.png" ]] && { echo "FAIL: step_$i.png should have been converted" >&2; exit 1; }
  done
  head -c 3 "$DEST/step_0.jpg" | od -An -tx1 | grep -q 'ff d8 ff' \
    || { echo 'FAIL: step_0.jpg is not a JPEG' >&2; exit 1; }
  grep -q '"screenshot_file": "step_0.jpg"' "$DEST/traj.jsonl" \
    || { echo 'FAIL: traj.jsonl screenshot_file not rewritten to .jpg' >&2; exit 1; }
  grep -q '"response": "r0"' "$DEST/traj.jsonl" \
    || { echo 'FAIL: traj.jsonl lost non-screenshot fields' >&2; exit 1; }
  python3 - "$DEST/artifact_manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert m["image_format"] == "jpeg", m["image_format"]
assert m["image_jpeg_quality"] == 95, m["image_jpeg_quality"]
assert m["converted_from"] == "png", m["converted_from"]
assert m["session_id"] == "sk-polar-aaa"
assert m["batch_id"] == "mybatch"
assert m["end_reason"] == "model_done"
assert m["file_count"] == len(m["files"]) == 6, m["file_count"]
assert all(f["sha256"] and f["bytes"] > 0 for f in m["files"])
PY
else
  echo 'note: PIL unavailable, skipping JPEG conversion assertions'
fi

[[ -e "$STAGING/sess-a" ]] && { echo 'FAIL: staged dir not removed after verified upload' >&2; exit 1; }
# azcopy 每次调用约 1s CPU，首次尝试没有陈旧副本可清，不应白花这一次
[[ -s "$TMP_ROOT/removes.log" ]] \
  && { cat "$TMP_ROOT/removes.log"; echo 'FAIL: first attempt must not call azcopy remove' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 2. --keep-png leaves the originals alone
# ---------------------------------------------------------------------------
stage_session sess-b 'sk-polar-bbb' 'mybatch-02-vlc-bbb' 'mybatch'
run_uploader --keep-png >"$TMP_ROOT/run2.log" 2>&1 || { cat "$TMP_ROOT/run2.log"; exit 1; }
DEST_B="$TMP_ROOT/remote/tmp/osworld_session_artifacts/mybatch/testhost/mybatch-02-vlc-bbb/sk-polar-bbb"
[[ -f "$DEST_B/step_0.png" ]] || { echo 'FAIL: --keep-png did not upload PNG' >&2; exit 1; }
grep -q '"screenshot_file": "step_0.png"' "$DEST_B/traj.jsonl" \
  || { echo 'FAIL: --keep-png must not rewrite traj.jsonl' >&2; exit 1; }
python3 -c "
import json,sys
m=json.load(open('$DEST_B/artifact_manifest.json'))
assert m['image_format']=='png', m['image_format']
assert m['image_jpeg_quality'] is None
"

# ---------------------------------------------------------------------------
# 3. A staging dir without .ready is ignored (payload may still be landing)
# ---------------------------------------------------------------------------
mkdir -p "$STAGING/sess-c/payload"
printf 'x' >"$STAGING/sess-c/payload/step_0.png"
run_uploader >"$TMP_ROOT/run3.log" 2>&1 || { cat "$TMP_ROOT/run3.log"; exit 1; }
[[ -d "$STAGING/sess-c" ]] || { echo 'FAIL: sentinel-less dir must be left alone' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 4. Verification mismatch parks the session instead of deleting it
# ---------------------------------------------------------------------------
stage_session sess-d 'sk-polar-ddd' 'mybatch-03-os-ddd' 'mybatch'
cp "$TMP_ROOT/bin/azcopy" "$TMP_ROOT/bin/azcopy.good"
cat >"$TMP_ROOT/bin/azcopy" <<'BASH'
#!/usr/bin/env bash
set -Eeuo pipefail
case "${1:?}" in
  copy) echo 'Final Job Status: Completed' ;;
  remove) echo 'Final Job Status: Completed' ;;
  list) echo 'INFO: Authenticating to source using Azure AD'; echo 'bogus.txt; Content Length: 1' ;;
  *) exit 2 ;;
esac
BASH
chmod +x "$TMP_ROOT/bin/azcopy"
rc=0
run_uploader --max-attempts 1 >"$TMP_ROOT/run4.log" 2>&1 || rc=$?
[[ $rc -eq 0 ]] || { cat "$TMP_ROOT/run4.log"; echo "FAIL: uploader crashed (rc=$rc) instead of parking" >&2; exit 1; }
[[ -d "$STAGING/failed/sess-d" ]] || {
  cat "$TMP_ROOT/run4.log"
  echo 'FAIL: mismatched upload should be parked under failed/' >&2
  exit 1
}
[[ -f "$STAGING/failed/sess-d/payload/step_0.png" ]] \
  || { echo 'FAIL: parked session lost its payload' >&2; exit 1; }
[[ -e "$STAGING/failed/sess-d/upload" ]] \
  && { echo 'FAIL: parked session should drop the regenerable upload copy' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 5. retry-failed puts parked sessions back in the queue and they then succeed
# ---------------------------------------------------------------------------
mv "$TMP_ROOT/bin/azcopy.good" "$TMP_ROOT/bin/azcopy"
"$UPLOADER" retry-failed --staging-root "$STAGING" --state-root "$STATE" \
  --host-label testhost --sas-file "$TMP_ROOT/write.sas" >"$TMP_ROOT/run5.log" 2>&1
[[ -d "$STAGING/sess-d" ]] || { cat "$TMP_ROOT/run5.log"; echo 'FAIL: retry-failed did not requeue' >&2; exit 1; }
[[ -e "$STAGING/failed/sess-d" ]] && { echo 'FAIL: requeued session still in failed/' >&2; exit 1; }
run_uploader >"$TMP_ROOT/run5b.log" 2>&1
grep -q 'drained 1 session' "$TMP_ROOT/run5b.log" \
  || { cat "$TMP_ROOT/run5b.log"; echo 'FAIL: requeued session did not upload' >&2; exit 1; }
grep -q 'mybatch-03-os-ddd' "$TMP_ROOT/removes.log" \
  || { cat "$TMP_ROOT/removes.log"; echo 'FAIL: requeued session must clear the remote prefix first' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 6. A malformed staged dir is parked, not skipped forever nor counted as drained
# ---------------------------------------------------------------------------
mkdir -p "$STAGING/sess-bad/payload"
printf 'not json' >"$STAGING/sess-bad/.ready"
run_uploader >"$TMP_ROOT/run6.log" 2>&1
grep -q 'drained 0 session' "$TMP_ROOT/run6.log" \
  || { cat "$TMP_ROOT/run6.log"; echo 'FAIL: malformed dir must not count as drained' >&2; exit 1; }
[[ -d "$STAGING/failed/sess-bad" ]] \
  || { cat "$TMP_ROOT/run6.log"; echo 'FAIL: malformed dir must be parked, not left to loop' >&2; exit 1; }
[[ -e "$STAGING/sess-bad" ]] && { echo 'FAIL: malformed dir left in queue' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 7. A PNG-format agent keeps PNG even without --keep-png (lossy re-encode of the
#    only surviving original would be wrong)
# ---------------------------------------------------------------------------
stage_session sess-png 'sk-polar-png' 'mybatch-04-os-png' 'mybatch' PNG
run_uploader >"$TMP_ROOT/run7.log" 2>&1 || { cat "$TMP_ROOT/run7.log"; exit 1; }
DEST_P="$TMP_ROOT/remote/tmp/osworld_session_artifacts/mybatch/testhost/mybatch-04-os-png/sk-polar-png"
[[ -f "$DEST_P/step_0.png" ]] \
  || { echo 'FAIL: PNG-format agent must not be re-encoded to JPEG' >&2; exit 1; }
grep -q '"screenshot_file": "step_0.png"' "$DEST_P/traj.jsonl" \
  || { echo 'FAIL: PNG run must not rewrite traj.jsonl' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 8. Dot-only path segments are rejected instead of collapsing the blob layout
# ---------------------------------------------------------------------------
stage_session sess-trav 'sk-polar-trav' '..' '..'
run_uploader >"$TMP_ROOT/run8.log" 2>&1 || { cat "$TMP_ROOT/run8.log"; exit 1; }
grep -q 'osworld_session_artifacts/unknown-batch/testhost/unknown-task/' "$TMP_ROOT/run8.log" \
  || { cat "$TMP_ROOT/run8.log"; echo 'FAIL: ".." segments must fall back, not traverse' >&2; exit 1; }
[[ -d "$TMP_ROOT/remote/tmp/osworld_session_artifacts/unknown-batch/testhost/unknown-task/sk-polar-trav" ]] \
  || { echo 'FAIL: sanitized destination not created' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 9. Stale .partial- claims are recovered when complete, discarded when not
# ---------------------------------------------------------------------------
mkdir -p "$STAGING/.partial-sess-recover/payload" "$STAGING/.partial-sess-junk/payload"
printf 'x' >"$STAGING/.partial-sess-junk/payload/step_0.png"
stage_session tmp-src 'sk-polar-rec' 'mybatch-05-os-rec' 'mybatch'
mv "$STAGING/tmp-src/payload" "$STAGING/.partial-sess-recover/payload2"
rm -rf "$STAGING/.partial-sess-recover/payload"
mv "$STAGING/.partial-sess-recover/payload2" "$STAGING/.partial-sess-recover/payload"
mv "$STAGING/tmp-src/.ready" "$STAGING/.partial-sess-recover/.ready"
rm -rf "$STAGING/tmp-src"
touch -d '2 hours ago' "$STAGING/.partial-sess-recover" "$STAGING/.partial-sess-junk"
run_uploader >"$TMP_ROOT/run9.log" 2>&1 || { cat "$TMP_ROOT/run9.log"; exit 1; }
grep -q 'recovered interrupted claim' "$TMP_ROOT/run9.log" \
  || { cat "$TMP_ROOT/run9.log"; echo 'FAIL: complete .partial- claim should be recovered' >&2; exit 1; }
[[ -e "$STAGING/.partial-sess-junk" ]] \
  && { echo 'FAIL: incomplete .partial- claim should be discarded' >&2; exit 1; }
[[ -e "$STAGING/.partial-sess-recover" ]] \
  && { echo 'FAIL: recovered claim should no longer be .partial-' >&2; exit 1; }
[[ -d "$TMP_ROOT/remote/tmp/osworld_session_artifacts/mybatch/testhost/mybatch-05-os-rec/sk-polar-rec" ]] \
  || { cat "$TMP_ROOT/run9.log"; echo 'FAIL: recovered claim was not actually uploaded' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 9b. A complete .partial- claim must survive a name collision, not be deleted
# ---------------------------------------------------------------------------
stage_session sess-collide 'sk-polar-col' 'mybatch-06-os-col' 'mybatch'
mkdir -p "$STAGING/.partial-sess-collide/payload"
cp -a "$STAGING/sess-collide/payload/." "$STAGING/.partial-sess-collide/payload/"
cp "$STAGING/sess-collide/.ready" "$STAGING/.partial-sess-collide/.ready"
printf 'PRECIOUS' >"$STAGING/.partial-sess-collide/payload/marker.txt"
touch -d '2 hours ago' "$STAGING/.partial-sess-collide"
run_uploader >"$TMP_ROOT/run9b.log" 2>&1 || { cat "$TMP_ROOT/run9b.log"; exit 1; }
grep -q 'discarding incomplete' "$TMP_ROOT/run9b.log" \
  && { cat "$TMP_ROOT/run9b.log"; echo 'FAIL: a COMPLETE claim was discarded on name collision' >&2; exit 1; }
find "$TMP_ROOT/remote" -name marker.txt | grep -q . \
  || { cat "$TMP_ROOT/run9b.log"; echo 'FAIL: colliding complete claim was lost' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 9c. .partial- claims are invisible to the drain scan until published
# ---------------------------------------------------------------------------
stage_session sess-inflight 'sk-polar-inf' 'mybatch-07-os-inf' 'mybatch'
mv "$STAGING/sess-inflight" "$STAGING/.partial-sess-inflight"
run_uploader >"$TMP_ROOT/run9c.log" 2>&1 || { cat "$TMP_ROOT/run9c.log"; exit 1; }
grep -q 'drained 0 session' "$TMP_ROOT/run9c.log" \
  || { cat "$TMP_ROOT/run9c.log"; echo 'FAIL: an unpublished .partial- claim must not be drained' >&2; exit 1; }
[[ -d "$STAGING/.partial-sess-inflight/payload" ]] \
  || { echo 'FAIL: in-flight claim was consumed' >&2; exit 1; }
rm -rf "$STAGING/.partial-sess-inflight"

# ---------------------------------------------------------------------------
# 9d. retry-failed must not ping-pong a permanently malformed session
# ---------------------------------------------------------------------------
mkdir -p "$STAGING/sess-bad2/payload"
printf 'not json' >"$STAGING/sess-bad2/.ready"
run_uploader >"$TMP_ROOT/run9d.log" 2>&1
"$UPLOADER" retry-failed --staging-root "$STAGING" --state-root "$STATE" \
  --host-label testhost --sas-file "$TMP_ROOT/write.sas" >"$TMP_ROOT/run9d2.log" 2>&1
grep -q 'permanently malformed' "$TMP_ROOT/run9d2.log" \
  || { cat "$TMP_ROOT/run9d2.log"; echo 'FAIL: malformed session should not be requeued' >&2; exit 1; }
[[ -e "$STAGING/sess-bad2" ]] && { echo 'FAIL: malformed session ping-ponged back' >&2; exit 1; }

# ---------------------------------------------------------------------------
# 10. status exits 0 before the daemon has ever run
# ---------------------------------------------------------------------------
"$UPLOADER" status --staging-root "$STAGING" --state-root "$TMP_ROOT/fresh-state" \
  --host-label testhost >/dev/null 2>&1 \
  || { echo 'FAIL: status must exit 0 on a fresh host' >&2; exit 1; }

echo 'osworld_artifact_uploader tests passed'
