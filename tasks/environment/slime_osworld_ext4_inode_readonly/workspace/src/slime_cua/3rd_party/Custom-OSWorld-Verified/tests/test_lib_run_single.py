import os
import json
import tempfile
import unittest
from unittest.mock import patch

from run.lib_run_single import (
    _execute_env_actions_response,
    _log_response_step,
    capture_initial_observation,
)


class FakeEnv:
    def __init__(self, screenshot=b"fake-png"):
        self._obs = {
            "screenshot": screenshot,
            "accessibility_tree": None,
            "terminal": None,
            "instruction": "demo",
        }

    def _get_obs(self):
        return self._obs


class FakeStepEnv:
    def __init__(self):
        self.calls = []

    def step(self, action, pause, skip_screenshot=False):
        self.calls.append((action, pause, skip_screenshot))
        obs = {
            "screenshot": f"png-{len(self.calls)}".encode(),
            "accessibility_tree": None,
            "terminal": None,
            "instruction": "demo",
        }
        reward = float(len(self.calls))
        done = action == "finish"
        info = {"action": action}
        return obs, reward, done, info


class FakeArgs:
    sleep_after_execution = 5.0


class CaptureInitialObservationTests(unittest.TestCase):
    def test_writes_step0_after_wait(self):
        env = FakeEnv()

        with tempfile.TemporaryDirectory() as tmpdir, patch("lib_run_single.time.sleep") as mock_sleep:
            obs = capture_initial_observation(env, tmpdir)

            self.assertEqual(obs["screenshot"], b"fake-png")
            mock_sleep.assert_called_once_with(60)
            with open(os.path.join(tmpdir, "step_0.png"), "rb") as f:
                self.assertEqual(f.read(), b"fake-png")

    def test_writes_optional_aliases(self):
        env = FakeEnv()

        with tempfile.TemporaryDirectory() as tmpdir, patch("lib_run_single.time.sleep"):
            capture_initial_observation(env, tmpdir, extra_filenames=["initial_state.png"])

            for filename in ("step_0.png", "initial_state.png"):
                with open(os.path.join(tmpdir, filename), "rb") as f:
                    self.assertEqual(f.read(), b"fake-png")

    def test_response_based_logging_uses_one_screenshot_per_response(self):
        env = FakeStepEnv()
        obs = {
            "screenshot": b"before",
            "accessibility_tree": None,
            "terminal": None,
            "instruction": "demo",
        }

        response_timestamp, final_obs, reward, done, info, action_results = _execute_env_actions_response(
            env,
            ["click", "finish"],
            obs,
            step_idx=0,
            args=FakeArgs(),
        )

        self.assertEqual(env.calls, [("click", 5.0, True), ("finish", 5.0, False)])
        self.assertEqual(len(action_results), 2)
        self.assertEqual(reward, 2.0)
        self.assertTrue(done)
        self.assertEqual(info, {"action": "finish"})
        self.assertEqual(final_obs["screenshot"], b"png-2")

        with tempfile.TemporaryDirectory() as tmpdir:
            _log_response_step(
                tmpdir,
                step_idx=0,
                response_timestamp=response_timestamp,
                obs=final_obs,
                response="model response",
                actions=["click", "finish"],
                action_results=action_results,
                reward=reward,
                done=done,
                info=info,
            )

            png_files = [name for name in os.listdir(tmpdir) if name.endswith(".png")]
            self.assertEqual(len(png_files), 1)

            with open(os.path.join(tmpdir, "traj.jsonl"), "r", encoding="utf-8") as f:
                entry = json.loads(f.read().strip())

            self.assertEqual(entry["step_num"], 1)
            self.assertEqual(entry["response"], "model response")
            self.assertEqual(entry["actions"], ["click", "finish"])
            self.assertEqual(len(entry["action_results"]), 2)
            self.assertEqual(entry["screenshot_file"], png_files[0])


if __name__ == "__main__":
    unittest.main()
