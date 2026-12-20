"""
Automated UI Screenshot Capture & Smoke Test for the AI Resume Analyzer App.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websockets

BASE_DIR = Path(__file__).resolve().parent
SHOTS_DIR = BASE_DIR / "assets" / "screenshots"
APP_PORT = 8509
CDP_PORT = 9229
CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser() -> Path:
    for p in CHROME_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No Chrome or Edge executable found.")


def wait_for_port(port: int, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.4)
    raise TimeoutError(f"Port {port} did not open within {timeout}s.")


def wait_for_http(url: str, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"URL {url} did not respond 200 within {timeout}s.")


class CDPClient:
    def __init__(self, ws):
        self.ws = ws
        self._id = 0

    async def send(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        msg_id = self._id
        payload = {"id": msg_id, "method": method}
        if params:
            payload["params"] = params
        await self.ws.send(json.dumps(payload))
        while True:
            data = json.loads(await self.ws.recv())
            if data.get("id") == msg_id:
                if "error" in data:
                    raise RuntimeError(f"CDP error in {method}: {data['error']}")
                return data.get("result", {})

    async def eval_js(self, expr: str):
        res = await self.send(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        return res.get("result", {}).get("value")

    async def screenshot(self, path: Path) -> None:
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(res["data"])
        path.write_bytes(data)
        print(f"Captured {path.name} ({len(data) / 1024:.1f} KB)")


async def wait_ready(cdp: CDPClient, timeout: float = 40.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        text = await cdp.eval_js("document.body ? document.body.innerText : ''")
        if text and "AI resume studio" in text and "Create resume" in text:
            await asyncio.sleep(3.5)
            return
        await asyncio.sleep(0.6)
    raise TimeoutError("Streamlit UI did not render.")


async def wait_idle(cdp: CDPClient, extra: float = 2.6) -> None:
    await asyncio.sleep(0.7)
    for _ in range(30):
        running = await cdp.eval_js("!!document.querySelector('[data-testid=\"stStatusWidget\"] svg')")
        if not running:
            break
        await asyncio.sleep(0.35)
    await asyncio.sleep(extra)


async def capture_all() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    browser_exe = find_browser()
    print(f"Using browser: {browser_exe}")

    temp_home = BASE_DIR / "temp"
    (temp_home / ".streamlit").mkdir(parents=True, exist_ok=True)
    (temp_home / ".streamlit" / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")
    env = os.environ.copy()
    env["USERPROFILE"] = str(temp_home)
    env["HOME"] = str(temp_home)

    log_file = open(BASE_DIR / "temp_streamlit.log", "w", encoding="utf-8")
    streamlit_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(BASE_DIR / "app.py"),
            "--server.port",
            str(APP_PORT),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        cwd=str(BASE_DIR),
    )

    user_data_dir = temp_home / "chrome_profile"
    user_data_dir.mkdir(parents=True, exist_ok=True)
    browser_proc = None

    try:
        try:
            wait_for_http(f"http://127.0.0.1:{APP_PORT}/_stcore/health", timeout=45.0)
        except TimeoutError:
            log_file.flush()
            out = (BASE_DIR / "temp_streamlit.log").read_text(encoding="utf-8", errors="ignore")
            raise RuntimeError(f"Streamlit failed to start:\n{out[:2000]}")
        print("Streamlit server is healthy.")

        browser_proc = subprocess.Popen(
            [
                str(browser_exe),
                "--headless=new",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--remote-allow-origins=*",
                f"--remote-debugging-port={CDP_PORT}",
                f"--user-data-dir={user_data_dir}",
                "--window-size=1440,1080",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                f"http://127.0.0.1:{APP_PORT}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        wait_for_port(CDP_PORT, timeout=25.0)
        time.sleep(1.5)

        with urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=5.0) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        ws_url = next(t for t in targets if t.get("type") == "page")["webSocketDebuggerUrl"]

        async with websockets.connect(ws_url, max_size=25 * 1024 * 1024) as ws:
            cdp = CDPClient(ws)
            await cdp.send("Page.enable")
            await cdp.send("Runtime.enable")
            await cdp.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 1080, "deviceScaleFactor": 1.25, "mobile": False},
            )
            await wait_ready(cdp)
            await wait_idle(cdp, extra=4.5)
            for _ in range(25):
                svg_count = await cdp.eval_js("document.querySelectorAll('.js-plotly-plot svg').length")
                if svg_count and svg_count >= 2:
                    break
                await asyncio.sleep(0.4)
            await asyncio.sleep(1.5)

            err_text = await cdp.eval_js(
                "Array.from(document.querySelectorAll('[data-testid=\"stException\"]')).map(e => e.innerText).join('\\n')"
            )
            if err_text:
                raise RuntimeError(f"Streamlit exception:\n{err_text}")

            async def click_tab(substr: str) -> None:
                res = await cdp.eval_js(
                    f"""
                    (() => {{
                        const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
                        const target = tabs.find(t => (t.textContent || '').includes({json.dumps(substr)}));
                        if (!target) return {{ found: false }};
                        const r = target.getBoundingClientRect();
                        return {{ found: true, x: r.left + r.width / 2, y: r.top + r.height / 2, text: target.textContent.trim() }};
                    }})()
                    """
                )
                if res and res.get("found"):
                    x, y = res["x"], res["y"]
                    await cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
                    await cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
                print(f"Clicked tab '{substr}': {res}")
                await wait_idle(cdp, extra=3.2)

            await cdp.screenshot(SHOTS_DIR / "ss_01_analyzer.png")
            await click_tab("Create resume")
            await cdp.screenshot(SHOTS_DIR / "ss_05_create_resume.png")
            await click_tab("Job matches")
            await cdp.screenshot(SHOTS_DIR / "ss_02_recommendations.png")
            await click_tab("JD matcher")
            await cdp.screenshot(SHOTS_DIR / "ss_03_jd_matcher.png")
            await click_tab("Dataset & architecture")
            await cdp.screenshot(SHOTS_DIR / "ss_04_dataset_arch.png")

    finally:
        if browser_proc is not None:
            browser_proc.terminate()
            try:
                browser_proc.wait(timeout=5)
            except Exception:
                browser_proc.kill()
        streamlit_proc.terminate()
        try:
            streamlit_proc.wait(timeout=5)
        except Exception:
            streamlit_proc.kill()
        try:
            log_file.close()
        except Exception:
            pass
        try:
            (BASE_DIR / "temp_streamlit.log").unlink(missing_ok=True)
        except OSError:
            pass
        shutil.rmtree(temp_home, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(capture_all())
