"""Browser tests for the extension's background worker (extension/background.js).

The worker sends the image to the API and turns the answer (or the error) into what the
results window shows. Version 1.4.1 nearly shipped without `return await res.json()`: every
analysis would have looked like it succeeded, with nothing in it. These tests pin that down.

The worker's file runs in a plain page here: chrome.* is replaced by do-nothing stubs, and
fetch by a fake server that records each request and answers what the test asks for.

Needs Playwright and its Chromium build (see test_picker.py). Run: pytest tests/extension --noconftest
"""

import json
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "extension"

# chrome.* stubs: every listener registration is accepted and ignored.
# The fake fetch serves a tiny PNG for the image and window.answer for the API.
STUB = """
const listener = () => ({ addListener() {} });
window.chrome = {
  runtime: { onInstalled: listener(), onStartup: listener(), onMessage: listener(), id: 'test' },
  contextMenus: { onClicked: listener() },
  storage: { onChanged: listener(), sync: { get: async (d) => d } },
  permissions: { onAdded: listener(), onRemoved: listener(), contains: async () => true },
};
window.importScripts = () => {};          // config.js and access.js are added as script tags instead
window.requests = [];
window.answer = { status: 200, body: { prediction: 'REAL', confidence: 0.1 } };
const PNG = Uint8Array.from(atob(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
), (c) => c.charCodeAt(0));
window.fetch = async (url, opts = {}) => {
  if (url.startsWith('https://images.test/')) return new Response(new Blob([PNG], { type: 'image/png' }));
  window.requests.push({ url, key: opts.headers?.['X-API-Key'] });
  const { status, body } = window.answer;
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
};
"""

SETTINGS = {"apiKey": "demo-public", "apiUrl": "https://api.test", "mode": "explain"}


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # browser binary not installed
            pytest.skip(f"Chromium for Playwright is not available: {e}")
        yield b
        b.close()


@pytest.fixture()
def worker(browser):
    """A page running background.js, ready for analyze() and friendly() to be called."""
    pg = browser.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.add_init_script(STUB)
    pg.goto("about:blank")
    for name in ("config.js", "access.js", "background.js"):
        pg.add_script_tag(path=str(EXT / name))
    yield pg
    assert not errors, f"page errors: {errors}"
    pg.close()


def analyze(pg, mode="explain", status=200, body=None):
    """Runs analyze() against the fake server; returns the result or the friendly error."""
    pg.evaluate("a => { window.answer = a; }", {"status": status, "body": body or {}})
    return pg.evaluate(
        """async (s) => {
            try { return { ok: true, result: await analyze('https://images.test/cat.png', s) }; }
            catch (e) { return { ok: false, error: friendly(e) }; }
        }""",
        {**SETTINGS, "mode": mode},
    )


# ---------- a successful analysis ----------
def test_the_servers_answer_reaches_the_results_window(worker):
    """The 1.4.1 near-miss: without `return`, this would be undefined."""
    verdict = {
        "prediction": "AI_GENERATED",
        "confidence": 0.91,
        "heatmap_base64": "abc",
    }
    out = analyze(worker, body=verdict)
    assert out == {"ok": True, "result": verdict}


def test_each_mode_calls_its_own_endpoint_with_the_key(worker):
    analyze(worker, mode="explain", body={"prediction": "REAL"})
    analyze(worker, mode="predict", body={"prediction": "REAL"})
    sent = worker.evaluate("window.requests")
    assert [r["url"] for r in sent] == [
        "https://api.test/v1/inference/explain",
        "https://api.test/v1/inference/predict",
    ]
    assert {r["key"] for r in sent} == {"demo-public"}


# ---------- errors, in words a person can act on ----------
def test_a_refused_image_shows_the_servers_reason(worker):
    reason = "Image too small: it must be at least 128 px on its shortest side."
    out = analyze(worker, status=400, body={"detail": reason})
    assert out == {"ok": False, "error": reason}


def test_the_rate_limit_points_to_fast_mode(worker):
    out = analyze(worker, status=429, body={"detail": "Rate limit exceeded"})
    assert not out["ok"] and "Fast mode" in out["error"]


def test_a_model_failure_gets_a_plain_sentence(worker):
    out = analyze(
        worker, status=500, body={"detail": "Traceback (most recent call last) ..."}
    )
    assert out == {
        "ok": False,
        "error": "The model stumbled on this image. Try another one.",
    }


def test_an_unknown_status_is_named_not_hidden(worker):
    out = analyze(worker, status=503)
    assert out == {"ok": False, "error": "The server answered 503."}


def test_filenames_survive_odd_addresses(worker):
    names = worker.evaluate(
        "[filenameFrom('https://x.test/a/b/photo.webp?w=800'), filenameFrom('data:image/png;base64,AAA'), filenameFrom('not a url')]"
    )
    assert names == ["photo.webp", "image.jpg", "image.jpg"]


def test_a_failed_image_download_says_so(worker):
    worker.evaluate(
        """() => { const real = window.fetch;
           window.fetch = async (u, o) => u.startsWith('https://images.test/') ? new Response('', { status: 404 }) : real(u, o); }"""
    )
    out = analyze(worker)
    assert out == {"ok": False, "error": "Could not download the image (HTTP 404)."}
    assert (
        json.loads(json.dumps(worker.evaluate("window.requests"))) == []
    )  # the API was never called
