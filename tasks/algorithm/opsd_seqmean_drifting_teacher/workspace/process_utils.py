"""Run and clean up only the dedicated session created for our rollout worker."""
import os
import signal
import subprocess
import time

import psutil


def session_members(group):
    members = []
    for process in psutil.process_iter(['pid', 'status']):
        try:
            if (process.info['status'] != psutil.STATUS_ZOMBIE
                    and os.getpgid(process.pid) == group and os.getsid(process.pid) == group):
                members.append(process.pid)
        except (ProcessLookupError, PermissionError, psutil.NoSuchProcess):
            continue
    return members


def run_worker(command, log, environment, timeout):
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                             env=environment, start_new_session=True)
    # This PGID is newly created by this Popen, never inferred from a name or
    # an unrelated historical PID. Spawned vLLM workers inherit the session.
    group = os.getpgid(child.pid)
    if group != child.pid:
        raise RuntimeError('Rollout worker did not create its dedicated process group')
    try:
        return child.wait(timeout=timeout)
    finally:
        try:
            os.killpg(group, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=10)
        deadline = time.monotonic() + 5
        while session_members(group) and time.monotonic() < deadline:
            time.sleep(.05)
        if session_members(group):
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 5
            while session_members(group) and time.monotonic() < deadline:
                time.sleep(.05)
            if session_members(group):
                raise RuntimeError(f'Our rollout session still has live processes: {session_members(group)}')
