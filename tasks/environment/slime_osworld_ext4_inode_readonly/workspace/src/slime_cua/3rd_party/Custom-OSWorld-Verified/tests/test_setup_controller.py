import json
import unittest
from unittest.mock import patch

from desktop_env.controllers.setup import SetupController


class FakePage:
    def __init__(self, url="about:blank"):
        self.url = url
        self.closed = False

    def goto(self, url, timeout=None, wait_until=None):
        self.url = url

    def close(self):
        self.closed = True

    def is_closed(self):
        return self.closed


class FakeContext:
    def __init__(self, pages=None):
        self.pages = list(pages or [])

    def new_page(self):
        page = FakePage()
        self.pages.append(page)
        return page


class FakeBrowser:
    def __init__(self, contexts):
        self.contexts = contexts
        self.closed = False

    def close(self):
        self.closed = True


class FakePlaywright:
    def __init__(self, browsers):
        self._browsers = iter(browsers)
        self.chromium = self

    def connect_over_cdp(self, _url):
        return next(self._browsers)


class FakePlaywrightManager:
    def __init__(self, browsers):
        self._playwright = FakePlaywright(browsers)

    def __enter__(self):
        return self._playwright

    def __exit__(self, exc_type, exc, tb):
        return False


class SetupControllerTests(unittest.TestCase):
    def test_chrome_open_tabs_retries_until_initial_page_exists(self):
        controller = SetupController(vm_ip="127.0.0.1", chromium_port=9222)
        target_url = "file:///home/user/test/index.html"

        empty_context = FakeContext([])
        default_page = FakePage("chrome://newtab/")
        ready_context = FakeContext([default_page])

        browsers = [
            FakeBrowser([empty_context]),
            FakeBrowser([ready_context]),
        ]

        with (
            patch("desktop_env.controllers.setup.sync_playwright", return_value=FakePlaywrightManager(browsers)),
            patch("desktop_env.controllers.setup._wait_for_chrome_ws_ready"),
            patch("desktop_env.controllers.setup.time.sleep"),
        ):
            result = controller._chrome_open_tabs_setup([target_url])

        self.assertIsNone(result)
        self.assertTrue(browsers[-1].closed)
        self.assertEqual(len(ready_context.pages), 2)
        self.assertEqual(ready_context.pages[1].url, target_url)
        self.assertFalse(ready_context.pages[1].closed)
        self.assertTrue(default_page.closed)

    def test_launch_setup_adds_chrome_stability_flags(self):
        controller = SetupController(vm_ip="127.0.0.1")
        sent_payloads = []

        class FakeResponse:
            status_code = 200
            text = "ok"

        def fake_post(_url, headers=None, data=None):
            sent_payloads.append(json.loads(data))
            return FakeResponse()

        with patch("desktop_env.controllers.setup.requests.post", side_effect=fake_post):
            controller._launch_setup(["google-chrome", "--remote-debugging-port=1337"])

        self.assertTrue(sent_payloads, "expected launch request to be sent")
        command = sent_payloads[0]["command"]
        rendered_command = " ".join(command)
        self.assertIn("--no-first-run", rendered_command)
        self.assertIn("--no-default-browser-check", rendered_command)
        self.assertIn("2>/tmp/osworld_chrome_stderr.log", rendered_command)

    def test_launch_setup_waits_for_cdp_when_requested(self):
        controller = SetupController(
            vm_ip="127.0.0.1",
            server_port=5000,
            chromium_port=1337,
        )

        class FakeResponse:
            status_code = 200
            text = "ok"

        with (
            patch(
                "desktop_env.controllers.setup.requests.post",
                return_value=FakeResponse(),
            ),
            patch(
                "desktop_env.controllers.setup._wait_for_chrome_ws_ready"
            ) as wait_for_ready,
        ):
            controller._launch_setup(
                ["google-chrome", "--remote-debugging-port=1337"],
                wait_for_cdp=True,
            )

        wait_for_ready.assert_called_once_with(
            "http://127.0.0.1:5000",
            "http://127.0.0.1:1337",
        )


if __name__ == "__main__":
    unittest.main()
