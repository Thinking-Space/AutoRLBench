# InfiniteWeb Task Setup Failure Investigation

## Problem

In experiment `gpt54miniIw200r2` (gpt-5.4-mini, 16 workers, num_envs=8), some InfiniteWeb tasks showed Chrome displaying a **GNOME Hotspot Login page** (`http://nmcheck.gnome.org/`) instead of the target website at step 1. The agent then wasted 10+ steps discovering the local website on its own.

**Example:** `website_examples/173_e-commerce___online__6` — agent saw Hotspot Login, spent 11 steps before finding `localhost:5000` via `ss -tlnp`.

## Root Cause Analysis

### Setup pipeline (per task)

| Step | Type | Action |
|------|------|--------|
| 0 | `set_system_time` | Set VM clock |
| 1 | `upload_file` | Upload website `.tar.gz` to VM |
| 2 | `execute` | Extract archive to `/home/user/{task_name}/` |
| 3 | `launch` | Start `google-chrome --remote-debugging-port=1337` |
| 4 | `launch` | Start `socat tcp-listen:9222,fork tcp:localhost:1337` |
| 5 | `chrome_open_tabs` | Open `file:///home/user/{task_name}/index.html` |
| 6 | `activate_window` | Focus Chrome window |

### Finding

- **Setup code is correct.** Local reproduction (`python3 test_173_setup.py`) successfully opens Chrome to the target website every time (single environment).
- **Failure is intermittent.** The same task (173) succeeded on other workers/runs in the same experiment — only some runs showed the Hotspot Login page.
- **No step_0.png exists** in the failed run's artifacts, suggesting the initial screenshot may also have been affected.

### Likely cause: Chrome startup race condition under `num_envs=8`

When `num_envs=8`, 8 QEMU VMs run simultaneously on one compute instance (Standard_D32d_v5, 32 vCPU, 125 GB RAM). Each VM independently:
1. Starts Docker container
2. Boots QEMU guest OS
3. Launches Chrome
4. Runs `chrome_open_tabs` via Chrome DevTools Protocol (CDP)

Under resource contention (8 VMs × Chrome startup), the `chrome_open_tabs` step (Step 5) may execute before Chrome has fully initialized. Chrome's default behavior on startup is to navigate to `nmcheck.gnome.org` for connectivity detection — if `chrome_open_tabs` fires too early, Chrome may override it with the Hotspot Login page, or the CDP connection may silently fail.

### Evidence

| Scenario | Result |
|----------|--------|
| Local single-env test | Setup succeeds, Chrome opens correct URL |
| Experiment with `num_envs=8` | Most tasks succeed, but some show Hotspot Login |
| Task 147 (same experiment, different worker) | Setup succeeded — Chrome opened correct URL at step 1 |
| Task 173 (worker 9) | Setup failed — Chrome showed Hotspot Login at step 1 |

## Impact

- **Partial:** Capable agents (like gpt-5.4-mini) can self-recover by discovering the local server (~11 extra steps, ~50% efficiency loss on affected tasks)
- **Non-recoverable for weaker agents** that cannot discover localhost services
- **Frequency unknown:** Need to audit all tasks in the experiment to determine what % were affected

## Potential Fixes

### 1. Add retry/wait in `chrome_open_tabs` (Recommended)

In `desktop_env/controllers/setup.py`, add a retry loop with verification:

```python
def _chrome_open_tabs_setup(self, urls_to_open):
    for attempt in range(3):
        self._open_tabs(urls_to_open)
        time.sleep(2)
        # Verify the correct URL is loaded
        current_url = self._get_current_url()
        if any(url in current_url for url in urls_to_open):
            return
    logger.warning(f"chrome_open_tabs: failed to open {urls_to_open} after 3 attempts")
```

### 2. Add delay between Chrome launch and tab open

Insert a `sleep` config step between `launch` (Chrome) and `chrome_open_tabs`:

```json
{"type": "sleep", "parameters": {"seconds": 5}}
```

### 3. Stagger VM startup in `run_multienv_gpt54.py`

The current gradual ramp-up (2 envs initially, +2 every 15 min) already helps, but the first 2 envs still compete. A longer initial delay (30s between the first 2 VMs) could reduce contention.

### 4. Add fallback URL hint in system prompt

For IW tasks, add to the agent's system prompt: "If the browser shows an unexpected page, check `localhost:5000` or `file:///home/user/` for the task website."

This doesn't fix the root cause but makes agents more resilient.

## How to Audit Affected Tasks

To check how many tasks in an experiment were affected:

```python
# Download all step_1 screenshots and check for Hotspot Login
# A task is affected if step_1 shows "Hotspot Login" or "nmcheck.gnome.org"
# Can be detected by checking if the step_1 screenshot matches a known Hotspot Login template
```

Or check the traj.jsonl for early exploration patterns:

```bash
# Tasks where agent searched for localhost or used ss/netstat in first 10 steps
grep -l "ss -tlnp\|localhost\|netstat\|nmcheck" /tmp/traj_*.jsonl
```

## Files Referenced

| File | Role |
|------|------|
| `desktop_env/controllers/setup.py` | Setup step execution (upload, execute, chrome_open_tabs) |
| `evaluation_examples/examples/website_examples/173_e-commerce___online__6.json` | Task config with setup steps |
| `run_multienv_gpt54.py` | Multi-env process launcher (gradual ramp-up) |
| `desktop_env/desktop_env.py:285` | `env.reset()` calls `setup_controller.setup()` |

## Reproduction

```bash
cd ~/Custom-OSWorld-Verified
# Single env (succeeds):
python3 /tmp/test_173_setup.py

# To reproduce the failure, need to run 8+ VMs simultaneously
# and observe which ones show Hotspot Login at step 1
```
