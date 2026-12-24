"""Exercise editable meme ideas offline with python -m experiments.idea_check."""

import re
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


def check(page):
    first = {"prompt": "Кот спит на звонящем будильнике.", "caption": "Уже утро?\nНет."}
    second = {"prompt": "Чайник зевает на кухне.", "caption": "Кто тут\nкого будит?"}
    other = {"prompt": "Космонавт плывёт за чашкой.", "caption": "Кофе\nулетел."}
    previous = {"id": "previous", "state": "done", "style": "comic", "created_at": 1}
    state = {
        "available": True,
        "unlimited": True,
        "job": previous,
        "results": [previous],
    }
    ideas, renders, errors, held = [], [], [], []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def respond(route):
        path = urlsplit(route.request.url).path
        if path == "/generate":
            route.fulfill(path="web/generate.html")
        elif path.startswith("/ui/"):
            route.fulfill(path=Path("web") / path.lstrip("/"))
        elif path == "/api/account":
            route.fulfill(json={"user": {"id": 1, "username": "Проверка"}})
        elif path == "/api/generation/idea" and route.request.method == "POST":
            ideas.append(route.request.post_data_json)
            held.append(route)
        elif path == "/api/generation":
            if route.request.method == "POST":
                renders.append(route.request.post_data_json)
                state["job"] = {**previous, "id": "new", "state": "running"}
            route.fulfill(json=state)
        elif path.startswith("/api/generation/") and path.endswith("/result"):
            route.fulfill(path="web/ui/smile.svg")
        else:
            route.abort()

    prompt, caption = page.locator("#prompt"), page.locator("#caption")
    runner, play = page.locator("#runner"), page.locator("#runner-play")
    score = page.locator("#runner-score")

    def ask(keyboard=False):
        with page.expect_request("**/api/generation/idea"):
            if keyboard:
                page.press("#topic", "Enter")
            else:
                page.click("#draft")
        expect(page.locator("#draft")).to_be_disabled()
        return held.pop()

    def start_game(keyboard=False):
        # A Playwright click scrolls the target into view, masking layout bugs.
        expect(runner).to_be_in_viewport(ratio=1)
        if keyboard:
            page.keyboard.press("Space")
            expect(play).to_be_focused()
        elif page.evaluate("navigator.maxTouchPoints > 0"):
            play.tap()
        else:
            play.click()
        expect(runner).to_have_attribute("data-state", "playing")
        expect(score).to_have_text(re.compile("[1-9]"))
        return int(score.inner_text())

    def verify(draft):
        expect(prompt).to_be_visible()
        expect(caption).to_be_visible()
        expect(prompt).to_be_editable()
        expect(caption).to_be_editable()
        expect(prompt).to_have_value(draft["prompt"])
        expect(caption).to_have_value(draft["caption"])

    page.route("**/*", respond)
    # This scenario plays the runner immediately while editing the next draft.
    page.add_init_script("localStorage.setItem('memdex:forge:seen:1', '1')")
    page.goto("http://memdex.test/generate?mode=idea")
    expect(page.locator("#result .result-links")).to_be_visible()
    page.fill("#topic", "Утро")
    pending = ask()
    sketch = page.locator(".sketch")
    expect(sketch).to_be_visible()
    reduced = page.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches")
    assert (
        sketch.evaluate("el => el.getAnimations({subtree:true}).length > 0") != reduced
    )
    points = start_game()
    expect(page.locator("#model")).to_be_hidden()

    page.click("#gallery button")
    expect(page.locator("#back-to-job")).to_be_visible()
    page.click("#back-to-job")
    expect(runner).to_be_visible()
    assert int(score.inner_text()) >= points

    page.click("label:has([name=mode][value=generate])")
    manual = {"prompt": "Ручное описание", "caption": "Мой текст"}
    prompt.fill(manual["prompt"])
    caption.fill(manual["caption"])
    page.click("label:has([name=mode][value=idea])")
    expect(runner).to_be_visible()
    assert int(score.inner_text()) >= points
    pending.fulfill(json=first)
    verify(first)
    expect(runner).to_be_hidden()
    expect(sketch).to_be_hidden()
    assert ideas == [{"topic": "Утро"}]

    edits = {"prompt": "Кот выключает будильник.", "caption": "Ещё минуту\nили сто"}
    prompt.fill(edits["prompt"])
    caption.fill(edits["caption"])
    page.click("label:has([name=mode][value=generate])")
    verify(manual)
    page.click("label:has([name=mode][value=idea])")
    verify(edits)
    expect(page.locator("#draft")).to_have_text("Ещё вариант")
    pending = ask(keyboard=True)
    start_game(keyboard=True)
    page.keyboard.down("Space")
    pending.fulfill(json=second)
    expect(runner).to_be_hidden()
    # A jump can finish after the game disappears, followed by another press.
    page.keyboard.up("Space")
    page.keyboard.press("Enter")
    page.keyboard.press("Space")
    expect(page.locator("#idea-note")).to_be_focused()
    verify(second)
    assert len(ideas) == 2 and not renders
    assert ideas[-1] == {"topic": "Утро", "previous": first}

    page.keyboard.press("Shift+Tab")
    expect(page.locator("#draft")).to_be_focused()
    caption.fill(edits["caption"])
    ask(keyboard=True).fulfill(status=503, json={"detail": "Помощник недоступен."})
    expect(page.locator("#idea-error")).to_have_text("Помощник недоступен.")
    expect(runner).to_be_hidden()
    page.keyboard.press("Enter")
    expect(page.locator("#idea-error")).to_be_focused()
    assert len(ideas) == 3 and not renders
    assert ideas[-1] == {"topic": "Утро", "previous": second}
    verify({"prompt": second["prompt"], "caption": edits["caption"]})

    page.fill("#topic", "Невесомость")
    expect(page.locator("#generate")).to_be_hidden()
    ask().fulfill(json=other)
    verify(other)
    assert ideas[-1] == {"topic": "Невесомость"}
    expect(page.locator("#idea-error")).to_be_empty()
    final = {"prompt": "Космонавт ловит кофе сачком.", "caption": "Лови момент\nИ кофе"}
    prompt.fill(final["prompt"])
    caption.fill(final["caption"])
    with page.expect_response("**/api/generation"):
        page.click("#generate")
    assert len(ideas) == 4 and len(renders) == 1
    assert "previous" not in renders[0]
    assert renders[0]["topic"] == "Невесомость"
    assert all(renders[0][key] == value for key, value in final.items())

    expect(page.locator("#waiting h2")).to_contain_text("Рисуем")
    # Expanding the draft form should keep a game in progress on screen.
    pending = ask()
    points = start_game()
    pending.fulfill(json=second)
    verify(second)
    expect(runner).to_be_in_viewport(ratio=1)
    expect(runner).to_have_attribute("data-state", "playing")
    assert int(score.inner_text()) >= points

    # A rendering job can also finish while the next idea is still being drafted.
    pending = ask()
    points = start_game()
    state["job"]["state"] = "done"
    state["results"].insert(0, state["job"])
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator("#gallery button")).to_have_count(2)
    expect(runner).to_be_visible()
    expect(runner).to_have_attribute("data-state", "playing")
    assert int(score.inner_text()) >= points
    pending.fulfill(json=first)
    verify(first)
    expect(runner).to_be_hidden()
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width, height in ((320, 700), (390, 844), (844, 390), (1360, 940)):
            page = browser.new_page(
                viewport={"width": width, "height": height},
                has_touch=width < 900,
                is_mobile=width < 900,
                reduced_motion="reduce" if width == 320 else "no-preference",
            )
            page.set_default_timeout(5000)
            check(page)
            print(f"Meme ideas OK at {width}×{height}")
            page.close()
        browser.close()
