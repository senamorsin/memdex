"""Check the pose controls offline with Playwright and its Chromium headless shell.

Run from the repository root with python -m experiments.pose_check.
"""

import io
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import expect, sync_playwright


def check(page):
    sent, errors = [], []
    offline = True
    page.on("pageerror", lambda error: errors.append(str(error)))

    def respond(route):
        nonlocal offline
        path = urlsplit(route.request.url).path
        if path == "/generate":
            route.fulfill(path="web/generate.html")
        elif path.startswith("/ui/"):
            route.fulfill(path=Path("web/ui") / Path(path).name)
        elif path == "/api/account":
            route.fulfill(json={"user": {"id": 1, "username": "Проверка"}})
        elif path == "/api/generation/idea":
            route.fulfill(json={"prompt": "Лекция в аудитории", "caption": "Утро"})
        elif path == "/api/generation":
            if offline:
                offline = False
                route.abort()
                return
            if route.request.method == "POST":
                sent.append(route.request.post_data_json)
            route.fulfill(json={"available": True, "unlimited": True, "results": []})
        else:
            route.abort()

    def submit():
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/api/generation")
        ):
            page.click("#generate")
        return sent[-1]

    page.route("**/*", respond)
    page.goto("http://memdex.test/generate")
    expect(page.locator("#issue")).to_contain_text("автоматически")
    page.fill("#prompt", "Мой черновик")
    page.wait_for_selector("#balance.unlimited")
    expect(page.locator("#prompt")).to_have_value("Мой черновик")
    assert not sent
    page.fill("#prompt", "В аудитории")
    caption = page.locator("#caption")
    caption.evaluate("el => el.scrollIntoView({block:'center'})")
    caption.fill("Вопрос к Соколову")
    pose = page.locator("#pose")
    expect(pose).to_be_visible()
    expect(caption).to_be_in_viewport(ratio=1)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    expect(page.locator("#pose-options button")).to_have_count(0)
    assert "pose" not in submit()
    pose.fill("Оглядывается через левое плечо,\nкамера чуть выше головы")
    page.click("label:has([name=style][value=lowres])")
    page.locator("#lowres-strength").press("ArrowLeft")
    body = submit()
    assert body["pose"] == "Оглядывается через левое плечо, камера чуть выше головы"
    assert body["style"] == "lowres" and body["lowres_strength"] == 64

    pose.fill("В прыжке")
    upload = page.locator("#reference")
    buf = io.BytesIO()
    Image.new("RGB", (160, 240), "white").save(buf, "PNG")
    photo = {"name": "pose.png", "mimeType": "image/png", "buffer": buf.getvalue()}
    upload.set_input_files(photo)
    toggle = page.locator("#pose-from-photo")
    toggle.check()
    expect(pose).to_be_hidden()
    expect(page.locator("#pose-hint")).to_be_hidden()
    upload.set_input_files(
        {"name": "bad.jpg", "mimeType": "image/jpeg", "buffer": b"?"}
    )
    expect(page.locator("#reference-message")).to_contain_text("прежнее фото")
    expect(toggle).to_be_checked()
    expect(page.locator("#attachment strong")).to_have_text("pose.png")
    upload.set_input_files({**photo, "name": "new.png"})
    expect(page.locator("#attachment strong")).to_have_text("new.png")
    body = submit()
    assert body["pose_from_reference"] and body["reference"] and "pose" not in body

    page.click("label:has([name=mode][value=idea])")
    page.fill("#topic", "О Соколове")
    expect(pose).to_be_hidden()
    page.click("#draft")
    expect(pose).to_have_value("")
    pose.fill("На стуле")
    assert submit()["pose"] == "На стуле"
    page.click("label:has([name=mode][value=generate])")
    expect(toggle).to_be_checked()
    page.click("#remove-reference")
    body = submit()
    assert body["pose"] == "В прыжке"
    assert "reference" not in body and "pose_from_reference" not in body
    caption.fill("Соколовский")
    expect(page.locator("#portrait")).to_be_hidden()
    assert "pose" not in submit()
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width, height in ((320, 430), (1360, 940)):
            page = browser.new_page(viewport={"width": width, "height": height})
            page.set_default_timeout(5000)
            check(page)
            print(f"Pose controls OK at {width}×{height}")
            page.close()
        browser.close()
