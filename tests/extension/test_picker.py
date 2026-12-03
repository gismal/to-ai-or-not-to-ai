"""Browser tests for the extension's image picker (extension/picker.js).

The picker exists for sites that cover their photos with a transparent layer, so these
tests build small pages that do exactly that and check what the picker sends back.
chrome.runtime is replaced by a stub that records messages instead of sending them.

Needs Playwright and its Chromium build:
    pip install playwright pillow pytest && playwright install chromium
Without them the whole module is skipped, so the main CI job is unaffected.
Run: pytest tests/extension --noconftest
"""

import re
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PICKER = ROOT / "extension" / "picker.js"
BACKGROUND = ROOT / "extension" / "background.js"

# Records what the picker would send, keeping only the file name for readable asserts.
STUB = """
window.sent = [];
window.chrome = { runtime: { sendMessage: (m) => window.sent.push(m.src.split('/').pop()) } };
"""

PAGE = """<!doctype html>
<head><style>div {{ outline: 0 !important }}</style></head>
<body style="margin:0">
  <!-- 1. A photo under a transparent overlay, itself ignoring the pointer -->
  <div style="position:relative;width:600px;height:400px;margin:40px">
    <img src="photo.jpg" style="width:600px;height:400px;display:block;{img_style}">
    <div style="position:absolute;inset:0"></div>
  </div>
  <!-- 2. A CSS background photo, covered by a stretched 1x1 lazy-load placeholder -->
  <div style="position:relative;width:400px;height:300px;margin:40px">
    <div style="width:400px;height:300px;background:url('background.jpg') center/cover"></div>
    <img src="pixel.png" style="position:absolute;inset:0;width:400px;height:300px">
  </div>
  <div style="height:2000px"></div>
</body>"""

# Where things are on screen (viewport 1000x800, nothing scrolled).
ON_PHOTO = (300, 200)
ON_BACKGROUND = (200, 650)
ON_NOTHING = (900, 100)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # browser binary not installed
            pytest.skip(f"Chromium for Playwright is not available: {e}")
        yield b
        b.close()


def make_site(folder: Path, img_style: str = "pointer-events:none") -> Path:
    Image.new("RGB", (600, 400), (70, 120, 160)).save(folder / "photo.jpg")
    Image.new("RGB", (400, 300), (40, 160, 90)).save(folder / "background.jpg")
    Image.new("RGB", (1, 1), (255, 255, 255)).save(folder / "pixel.png")
    page = folder / "index.html"
    page.write_text(PAGE.format(img_style=img_style))
    return page


@pytest.fixture()
def page(browser, tmp_path):
    pg = browser.new_page(viewport={"width": 1000, "height": 800})
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.add_init_script(STUB)
    pg.goto(make_site(tmp_path).as_uri())
    yield pg
    assert not errors, f"page errors: {errors}"
    pg.close()


def open_picker(pg) -> None:
    pg.add_script_tag(path=str(PICKER))
    pg.wait_for_timeout(150)


def sent(pg) -> list[str]:
    pg.wait_for_timeout(150)
    return pg.evaluate("window.sent")


def is_open(pg) -> bool:
    return pg.evaluate("document.querySelectorAll('aon-picker').length") == 1


# ---------- finding the photo ----------
def test_click_reaches_photo_through_overlay(page):
    open_picker(page)
    page.mouse.click(*ON_PHOTO)
    assert sent(page) == ["photo.jpg"]
    assert not is_open(page)


def test_click_finds_css_background_and_skips_placeholder(page):
    open_picker(page)
    page.mouse.click(*ON_BACKGROUND)
    assert sent(page) == ["background.jpg"]


def test_click_checks_what_is_under_it_not_the_opening_guess(page):
    """The pointer may not move after the menu closes; the click still decides."""
    open_picker(page)  # opening guess = the photo, the biggest image on screen
    page.mouse.click(*ON_BACKGROUND)
    assert sent(page) == ["background.jpg"]


def test_enter_accepts_the_opening_guess(page):
    open_picker(page)
    page.keyboard.press("Enter")
    assert sent(page) == ["photo.jpg"]


# ---------- leaving without checking ----------
def test_escape_closes_without_sending(page):
    open_picker(page)
    page.keyboard.press("Escape")
    assert sent(page) == []
    assert not is_open(page)


def test_right_click_closes_without_sending(page):
    open_picker(page)
    page.mouse.click(*ON_PHOTO, button="right")
    assert sent(page) == []
    assert not is_open(page)


def test_click_on_nothing_keeps_picker_open(page):
    open_picker(page)
    page.mouse.click(*ON_NOTHING)
    assert sent(page) == []
    assert is_open(page)


# ---------- behaving well on the page ----------
def test_opening_twice_does_not_stack_pickers(page):
    open_picker(page)
    open_picker(page)
    assert page.evaluate("document.querySelectorAll('aon-picker').length") == 1


def test_page_still_scrolls_while_picker_is_open(page):
    open_picker(page)
    page.mouse.move(800, 400)
    page.mouse.wheel(0, 600)
    page.wait_for_timeout(300)
    assert page.evaluate("scrollY") > 0
    assert is_open(page)


def test_can_reopen_after_closing(page):
    open_picker(page)
    page.keyboard.press("Escape")
    open_picker(page)
    page.mouse.click(*ON_PHOTO)
    assert sent(page) == ["photo.jpg"]


# ---------- background.js helper ----------
def test_data_urls_get_a_plain_file_name(browser):
    """A data: address has no name; without this the log got a random base64 fragment."""
    source = re.search(
        r"function filenameFrom\(url\) \{.*?\n\}", BACKGROUND.read_text(), re.DOTALL
    )
    assert source, "filenameFrom not found in background.js"
    pg = browser.new_page()
    names = pg.evaluate(
        f"""() => {{ {source.group(0)}
        return [filenameFrom('data:image/png;base64,iVBO/AA+b/cc=='),
                filenameFrom('https://example.com/a/photo.jpg?w=1')]; }}"""
    )
    pg.close()
    assert names == ["image.jpg", "photo.jpg"]


# ---------- the opening guess ----------
GALLERY = """<!doctype html><body style="margin:0">
  <div style="position:relative;width:800px;height:500px;margin:20px">
    <div style="width:800px;height:500px;background:url('main.jpg') center/contain no-repeat"></div>
    <div style="position:absolute;inset:0"></div>
  </div>
  <img src="thumb.jpg" style="width:200px;height:130px;margin:0 20px">
</body>"""


def test_opening_guess_includes_css_background_photos(browser, tmp_path):
    """Listing sites often show the main photo as a CSS background, and thumbnails as <img>.
    The guess must land on the big background photo, not the biggest <img>."""
    Image.new("RGB", (800, 500), (90, 90, 90)).save(tmp_path / "main.jpg")
    Image.new("RGB", (200, 130), (200, 60, 60)).save(tmp_path / "thumb.jpg")
    (tmp_path / "gallery.html").write_text(GALLERY)
    pg = browser.new_page(viewport={"width": 1000, "height": 800})
    pg.add_init_script(STUB)
    pg.goto((tmp_path / "gallery.html").as_uri())
    open_picker(pg)
    pg.keyboard.press("Enter")
    assert sent(pg) == ["main.jpg"]
    pg.close()
