"""Capture real screenshots of every UI page (Playwright + the system's Google Chrome).

Usage: .venv/bin/python scripts/ui_screenshots.py [config] [outdir]
Starts the Streamlit app on the saved artifacts, waits until each page has finished running, captures it.
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
cfg = sys.argv[1] if len(sys.argv) > 1 else "configs/full.yaml"
out = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "reports/screenshots")
out.mkdir(parents=True, exist_ok=True)
PORT = 8765
NAMES = ["overview", "explorer", "live_inference", "model_comparison", "analyses", "data_eda", "export"]

(ROOT / "logs").mkdir(exist_ok=True)
srv = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.headless", "true",
                        "--server.port", str(PORT), "--browser.gatherUsageStats", "false"], cwd=ROOT,
                       env={**os.environ, "RSP_CONFIG": cfg},
                       stdout=open(ROOT / "logs/ui_screenshot_server.log", "w"), stderr=subprocess.STDOUT)
try:
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2)
            break
        except Exception:
            time.sleep(1)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)   # installed Google Chrome
        except Exception:
            browser = p.chromium.launch(headless=True)                     # `python -m playwright install chromium`
        page = browser.new_page(viewport={"width": 1500, "height": 1100})
        for i, name in enumerate(NAMES):
            page.goto(f"http://localhost:{PORT}/?page={i}&run=1")
            page.wait_for_selector("[data-testid='stSidebar']", timeout=120_000)
            if name == "export":
                page.wait_for_selector("[data-testid='stDownloadButton']", timeout=120_000)
            # wait until the script run finished (status widget disappears) and images are loaded
            page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=180_000)
            page.wait_for_load_state("networkidle")
            time.sleep(2.5)
            path = out / f"ui_{i}_{name}.png"
            page.screenshot(path=str(path), full_page=False)
            print("captured", path.relative_to(ROOT))
        browser.close()
finally:
    srv.terminate()
