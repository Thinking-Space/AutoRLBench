import json
import logging
import platform
import time
from typing import Dict, Any, Union

import requests

logger = logging.getLogger("desktopenv.getters.website")


def _ensure_playwright_installed(env) -> bool:
    execute_url = f"http://{env.vm_ip}:{env.server_port}/execute"
    try:
        install_response = requests.post(
            execute_url,
            json={"command": ["pip3", "install", "playwright"], "shell": False},
            timeout=180
        )
        if install_response.status_code == 200:
            data = install_response.json()
            if data.get('returncode', 1) == 0:
                return True
        return False
    except Exception as e:
        logger.warning(f"[WEBSITE_EVAL] Error installing playwright: {e}")
        return False


def _evaluate_via_execute_endpoint(env, evaluation_logic: str, task_url: str = None) -> Union[float, None]:
    try:
        execute_url = f"http://{env.vm_ip}:{env.server_port}/execute"

        if not _ensure_playwright_installed(env):
            return None

        import base64
        encoded_logic = base64.b64encode(evaluation_logic.encode()).decode()
        encoded_url = base64.b64encode((task_url or '').encode()).decode() if task_url else ''

        python_code = f'''
import json
import base64
import subprocess
import time
from playwright.sync_api import sync_playwright

evaluation_logic = base64.b64decode("{encoded_logic}").decode()
task_url = base64.b64decode("{encoded_url}").decode() if "{encoded_url}" else None

def connect_to_chrome(p, max_retries=5):
    for attempt in range(max_retries):
        try:
            browser = p.chromium.connect_over_cdp("http://localhost:1337")
            return browser
        except Exception as e:
            if attempt == 0:
                try:
                    subprocess.run(["pkill", "-9", "chrome"], stderr=subprocess.DEVNULL)
                    subprocess.run(["pkill", "-9", "chromium"], stderr=subprocess.DEVNULL)
                    time.sleep(1)
                    subprocess.Popen(
                        ["google-chrome", "--remote-debugging-port=1337", "--no-first-run", "--no-default-browser-check"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    time.sleep(5)
                except:
                    pass
            elif attempt < max_retries - 1:
                time.sleep(2)
    return None

try:
    with sync_playwright() as p:
        browser = connect_to_chrome(p)
        if not browser:
            print(json.dumps({{"status": "error", "message": "Failed to connect to Chrome"}}))
        elif not browser.contexts:
            print(json.dumps({{"status": "error", "message": "No browser context"}}))
        else:
            if task_url:
                page = browser.contexts[0].new_page()
                page.goto(task_url, timeout=5000, wait_until="domcontentloaded")
            else:
                pages = browser.contexts[0].pages
                page = pages[0] if pages else browser.contexts[0].new_page()

            wrapped_logic = f"(function() {{{{ {{evaluation_logic}} }}}})()"
            result = page.evaluate(wrapped_logic)
            print(json.dumps({{"status": "success", "result": result}}))
except Exception as e:
    print(json.dumps({{"status": "error", "message": str(e)}}))
'''

        response = requests.post(
            execute_url,
            json={"command": ["python3", "-c", python_code], "shell": False},
            timeout=60
        )

        if response.status_code == 200:
            data = response.json()
            if data.get('status') == 'success':
                output = data.get('output', '').strip()
                if output:
                    try:
                        result_data = json.loads(output)
                        if result_data.get('status') == 'success':
                            result = result_data.get('result', 0.0)
                            if isinstance(result, (int, float)):
                                return float(result)
                            elif isinstance(result, bool):
                                return 1.0 if result else 0.0
                            return 0.0
                    except json.JSONDecodeError:
                        pass
        return None

    except Exception:
        return None


def get_website_localStorage_evaluation(env, config: Dict[str, Any]) -> float:
    evaluation_logic = config.get('evaluation_logic', '')
    if not evaluation_logic:
        logger.error("[WEBSITE_EVAL] No evaluation_logic provided")
        return 0.0

    website_dir = env.task_id.rsplit('_', 1)[0] if hasattr(env, 'task_id') else None
    task_url = f"file:///home/user/{website_dir}/index.html" if website_dir else None

    # Method 1: container execution via /execute endpoint
    result = _evaluate_via_execute_endpoint(env, evaluation_logic, task_url)
    if result is not None:
        return result

    # Method 2: direct CDP connection fallback
    logger.warning("[WEBSITE_EVAL] Container execution failed, falling back to direct CDP")
    try:
        from playwright.sync_api import sync_playwright
        host = env.vm_ip
        port = env.chromium_port
        server_port = env.server_port
        remote_debugging_url = f"http://{host}:{port}"
        backend_url = f"http://{host}:{server_port}"

        with sync_playwright() as p:
            browser = None
            for attempt in range(3):
                try:
                    browser = p.chromium.connect_over_cdp(remote_debugging_url, timeout=15000)
                    break
                except Exception as e:
                    if attempt < 2:
                        time.sleep(2)

            if not browser:
                app = 'chromium' if 'arm' in platform.machine() else 'google-chrome'
                command = [app, "--remote-debugging-port=1337"]
                payload = json.dumps({"command": command, "shell": False})
                headers = {"Content-Type": "application/json"}
                requests.post(backend_url + "/setup/launch", headers=headers, data=payload)
                time.sleep(5)
                browser = p.chromium.connect_over_cdp(remote_debugging_url, timeout=15000)

            if not browser or not browser.contexts:
                return 0.0

            if website_dir:
                page = browser.contexts[0].new_page()
                try:
                    page.goto(task_url, timeout=5000, wait_until='domcontentloaded')
                except Exception:
                    if browser.contexts[0].pages:
                        page = browser.contexts[0].pages[0]
            else:
                page = browser.contexts[0].pages[0] if browser.contexts[0].pages else browser.contexts[0].new_page()

            wrapped_logic = f"(function() {{ {evaluation_logic} }})()"
            try:
                result = page.evaluate(wrapped_logic)
                if isinstance(result, (int, float)):
                    return float(result)
                elif isinstance(result, bool):
                    return 1.0 if result else 0.0
                return 0.0
            except Exception:
                return 0.0

    except Exception as e:
        logger.error(f"[WEBSITE_EVAL] Unexpected error: {e}")
        return 0.0
