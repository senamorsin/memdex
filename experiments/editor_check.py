"""Offline Playwright regression checks for the editor and its local gallery."""

from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image
from playwright.sync_api import expect, sync_playwright


def png(color):
    data = BytesIO()
    Image.new("RGB", (480, 320), color).save(data, "PNG")
    return data.getvalue()


def check(page):
    errors, requests, edits = [], [], []
    original, edited = png("navy"), png("orange")
    job = "a" * 32
    page.on("pageerror", lambda e: errors.append(str(e)))

    def respond(route):
        url = urlsplit(route.request.url)
        path = url.path
        requests.append(path)
        if path == "/editor":
            route.fulfill(path="web/editor.html")
        elif path.startswith("/ui/"):
            route.fulfill(path=Path("web/ui") / Path(path).name)
        elif path == "/api/editor":
            route.fulfill(json={"name": "LaMa", "device": "cpu"})
        elif path == "/api/account":
            route.fulfill(json={"user": None})
        elif path == "/api/info":
            route.fulfill(
                json={
                    "examples": [
                        {"id": "a", "thumbnail": "/thumbnail/a", "image": "/image/a"},
                        {"id": "b", "image": "/image/b"},
                    ]
                }
            )
        elif path == "/api/search":
            assert parse_qs(url.query)["grid"] == ["1"]
            route.fulfill(json={"items": [{"id": "c", "caption": "Результат"}]})
        elif path == "/thumbnail/c":
            route.fulfill(status=404)
        elif path.startswith("/image/") or path == "/thumbnail/a":
            route.fulfill(body=original, content_type="image/png")
        elif path == "/api/meme/c/edits":
            edits.append(route.request.post_data_json)
            route.fulfill(status=202, json={"job": job})
        elif path == f"/api/edits/{job}":
            route.fulfill(json={"state": "done"})
        elif path == f"/api/edits/{job}/result":
            route.fulfill(body=edited, content_type="image/png")
        else:
            route.abort()

    page.route("**/*", respond)
    page.goto("http://localhost/editor")
    page.wait_for_function(
        """() => document.querySelectorAll('#choices img').length === 2 &&
            [...document.querySelectorAll('#choices img')].every(img => img.naturalWidth)"""
    )
    assert "/thumbnail/a" in requests and "/image/a" not in requests
    assert "/image/b" in requests
    page.fill("#query", "тест")
    page.press("#query", "Enter")
    page.wait_for_function(
        "() => document.querySelector('#choices img')?.getAttribute('src') === '/image/c'"
    )
    assert "/thumbnail/c" in requests
    page.click("#choices a")
    page.wait_for_function(
        "() => document.querySelector('#photo')?.naturalWidth === 480"
    )
    page.click('[data-top="0"]')
    page.fill("#phrase", "Новая подпись")
    page.click("#generate")
    expect(page.locator("#ready")).to_be_visible()
    assert len(edits) == 1 and edits[0]["text"] == "Новая подпись"
    page.click("#again")
    page.click("#picture-tab")
    apply = page.locator("#apply-picture")

    def choose(content):
        page.set_input_files(
            "#picture-file",
            {"name": "insert.png", "mimeType": "image/png", "buffer": content},
        )

    choose(original)
    expect(apply).to_be_enabled()
    choose(b"broken")
    expect(page.locator("#message")).to_contain_text("читаемая картинка")
    expect(apply).to_be_disabled()
    expect(page.locator("#box")).to_have_css("background-image", "none")
    choose(original)
    expect(apply).to_be_enabled()
    # Complete an older PNG export after the next selection has been made.
    page.evaluate("""() => {
        const encode = HTMLCanvasElement.prototype.toBlob
        HTMLCanvasElement.prototype.toBlob = function(cb, type) {
            HTMLCanvasElement.prototype.toBlob = encode
            encode.call(this, blob => {window.finish = () => cb(blob)}, type)
        }
    }""")
    apply.click()
    page.click('[data-top="0.75"]')
    page.wait_for_function("() => !!window.finish")
    page.evaluate("window.finish()")
    expect(page.locator("#picture-ready")).to_be_hidden()
    apply.click()
    expect(page.locator("#picture-ready")).to_be_visible()
    page.click("#picture-save")
    expect(page.locator("#gallery img")).to_have_count(1)
    page.click("#picture-again")
    page.click("#resume")
    expect(page.locator("#ready")).to_be_visible()
    page.reload()
    expect(page.locator("#ready")).to_be_visible()
    expect(page.locator("#gallery img")).to_have_count(1)
    page.click("#undo")
    expect(page.locator("#photo")).to_have_attribute("src", "/image/c")
    assert len(edits) == 1
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width, height in ((320, 700), (1360, 940)):
            page = browser.new_page(viewport={"width": width, "height": height})
            page.set_default_timeout(5000)
            check(page)
            print(f"Editor OK at {width}×{height}")
            page.close()
        browser.close()
