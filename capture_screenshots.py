"""
capture_screenshots.py
----------------------
Starts the CareerLens AI Flask server locally in a background thread,
verifies readiness via /api/health, and uses headless Google Chrome to capture
genuine high-resolution screenshots of the live running UI and outputs into
screenshots/*.png for inclusion in the Project Report PDF.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
from werkzeug.serving import make_server

BASE_DIR = Path(__file__).resolve().parent
SHOTS_DIR = BASE_DIR / "screenshots"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

HOST = "127.0.0.1"
PORT = 5055
BASE_URL = f"http://{HOST}:{PORT}"


def find_browser() -> str:
    for p in CHROME_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("No Chromium browser (Chrome/Edge) found for screenshots.")


class ServerThread(threading.Thread):
    def __init__(self, flask_app):
        super().__init__(daemon=True)
        self.server = make_server(HOST, PORT, flask_app)
        self.ctx = flask_app.app_context()
        self.ctx.push()

    def run(self):
        self.server.serve_forever()

    def shutdown(self):
        self.server.shutdown()


def wait_for_server(timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{BASE_URL}/api/health", timeout=2)
            if r.status_code == 200:
                return
        except requests.RequestException:
            time.sleep(0.25)
    raise RuntimeError("Flask server failed to start in time.")

def capture(browser_path: str, url: str, out_file: Path, width: int = 1440, height: int = 1100, budget_ms: int = 6000) -> None:
    cmd = [
        browser_path,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        f"--virtual-time-budget={budget_ms}",
        f"--screenshot={str(out_file)}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not out_file.exists():
        # Fallback to legacy --headless flag if needed
        cmd[1] = "--headless"
        res2 = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res2.returncode != 0 or not out_file.exists():
            raise RuntimeError(f"Failed capturing {url}: {res.stderr}\n{res2.stderr}")
    size_kb = out_file.stat().st_size / 1024
    print(f"Captured {out_file.name} ({size_kb:.1f} KB)")


def main() -> None:
    sys.path.insert(0, str(BASE_DIR))
    from app import app  # import after model exists

    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    print(f"Using browser: {browser}")

    server = ServerThread(app)
    server.start()
    try:
        wait_for_server()
        print(f"Flask server ready at {BASE_URL}")

        targets = [
            ("ui_home_ai_recommendation.png", f"{BASE_URL}/?persona=ai_researcher", 1440, 1280),
            ("ui_output_ux_designer.png", f"{BASE_URL}/?persona=ux_creative", 1440, 1280),
            ("ui_output_cybersecurity.png", f"{BASE_URL}/?persona=cyber_defender", 1440, 1200),
            ("ui_model_analytics.png", f"{BASE_URL}/?tab=analytics", 1440, 1300),
            ("ui_explore_careers.png", f"{BASE_URL}/?tab=careers", 1440, 1180),
            ("ui_dataset_explorer.png", f"{BASE_URL}/?tab=dataset", 1440, 980),
        ]

        for filename, url, w, h in targets:
            capture(browser, url, SHOTS_DIR / filename, width=w, height=h)

        print(f"\nAll {len(targets)} screenshots saved to {SHOTS_DIR}")
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()

