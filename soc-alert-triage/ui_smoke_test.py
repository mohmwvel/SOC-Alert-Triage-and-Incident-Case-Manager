"""External Playwright smoke test for the Streamlit SOC UI."""

import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


BASE_DIR = Path(__file__).resolve().parent


def wait_for_server(url: str, timeout_seconds: int = 30) -> None:
    import urllib.request

    started = time.time()
    while time.time() - started < timeout_seconds:
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Streamlit did not become healthy")


def main() -> int:
    port = 8511
    url = f"http://localhost:{port}"
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.headless",
            "true",
            "--server.port",
            str(port),
        ],
        cwd=BASE_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server(url)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(url, wait_until="domcontentloaded", timeout=30000)

            page.get_by_role("heading", name="SOC Alert Triage and Incident Case Manager").wait_for()
            page.get_by_text("Synthetic data only").wait_for()
            page.get_by_text("CIC-DDoS2019 (Development Model)", exact=True).wait_for()
            page.get_by_role("combobox", name="CIC detector").click()
            page.get_by_role(
                "option",
                name="IsolationForest-76 benign-only (experimental)",
            ).click()
            page.get_by_text("Experimental mode active for CIC benchmark data.").wait_for()
            page.get_by_role("combobox", name="CIC detector").click()
            page.get_by_role("option", name="ExtraTrees-80 baseline (default)").click()
            page.get_by_role("tab", name="2. Alert list").click()
            page.get_by_text("Filter the alerts by host or by severity").wait_for()

            page.get_by_role("tab", name="3. Review an alert").click()
            page.get_by_text("Pick an alert, read the details").wait_for()

            page.get_by_role("tab", name="4. Incident cases").click()
            page.get_by_text("Create a case").wait_for()

            page.get_by_role("tab", name="5. Dataset Manager").click()
            page.get_by_text("Dataset Manager", exact=True).wait_for()
            browser.close()
        print("UI smoke test passed")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
