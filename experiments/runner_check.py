"""Play the generation runner offline using Playwright's Chromium headless shell.

Run from the repository root with python -m experiments.runner_check.
"""

import io
import re
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import expect, sync_playwright


def check(page, first_visit=False):
    errors, submissions = [], []
    fail_next_poll = False
    instant_result = False
    page.on("pageerror", lambda error: errors.append(str(error)))
    state = {"available": True, "unlimited": True, "results": [], "job": None}
    image = io.BytesIO()
    Image.new("RGB", (768, 768), "#b699ff").save(image, "PNG")

    def respond(route):
        nonlocal fail_next_poll
        path = urlsplit(route.request.url).path
        if path == "/generate":
            route.fulfill(path="web/generate.html")
        elif path.startswith("/ui/"):
            route.fulfill(path=Path("web") / path.lstrip("/"))
        elif path == "/api/account":
            route.fulfill(json={"user": {"id": 1, "username": "Проверка"}})
        elif path == "/api/generation":
            if route.request.method == "POST":
                submissions.append(route.request.post_data_json)
                state["job"] = {
                    "id": f"run-{len(submissions)}",
                    "created_at": 1760000000,
                    "style": "comic",
                    "state": "done" if instant_result else "queued",
                    "ahead": 2,
                }
            elif fail_next_poll:
                fail_next_poll = False
                return route.abort()
            route.fulfill(json=state)
        elif re.fullmatch(r"/api/generation/run-\d+/result", path):
            route.fulfill(body=image.getvalue(), content_type="image/png")
        else:
            route.abort()

    runner = page.locator("#runner")
    play = runner.locator("#runner-play")
    canvas = play.locator("canvas")
    pause = runner.locator("#runner-pause")
    heading = page.locator("#waiting h2")

    def number(selector):
        counter = runner.locator(selector)
        expect(counter).to_have_text(re.compile(r"^\d+$"))
        return int(counter.inner_text())

    def check_state(expected):
        expect(runner).to_have_attribute("data-state", expected)
        expect(canvas).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        for selector in ("#preview", "#waiting", "#runner", "#runner-play"):
            assert page.locator(selector).evaluate(
                "el => el.scrollWidth <= el.clientWidth + 1"
            ), selector

    page.route("**/*", respond)
    # Step through every animation frame, including collisions, between inputs.
    page.clock.install(time="2026-01-01T00:00:00Z")
    page.clock.pause_at("2026-01-01T00:00:01Z")
    if not first_visit:
        page.add_init_script("localStorage.setItem('memdex:forge:seen:1', '1')")
    page.goto("http://localhost/generate")
    expect(runner).to_be_hidden()
    page.fill("#prompt", "Кот на подоконнике")
    page.click("#generate")
    expect(heading).to_contain_text("очереди")
    if first_visit:
        expect(runner).to_have_attribute("data-pixel", "1")
        page.clock.run_for(40)
        film = page.locator("#forge")
        expect(film).to_be_visible()
        assert film.evaluate("el => el.clientWidth === innerWidth")
        page.clock.fast_forward(3800)
        # The global Space shortcut must not start a run under the film.
        page.mouse.click(180, 355)
        page.keyboard.press("Space")
        expect(runner).to_have_attribute("data-state", "ready")
        for ms in (6000, 6100, 4300):
            page.clock.fast_forward(ms)
        expect(film).to_have_count(0)
        expect(play).to_be_focused()
        check_state("ready")
        page.keyboard.press("Space")
        page.clock.run_for(2600)
        check_state("over")
        expect(page.locator("#runner-progress")).to_be_visible()
        assert len(submissions) == 1
        # A loss must never block the final image or require another play.
        state["job"]["state"] = "done"
        state["results"] = [state["job"]]
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        expect(film).to_be_visible()
        expect(page.locator("#result img")).to_have_js_property("naturalWidth", 768)
        page.clock.fast_forward(1000)
        page.clock.fast_forward(4200)
        expect(film).to_have_count(0)
        expect(page.locator("#save-result")).to_be_visible()
        expect(page.locator("#forge-replay")).not_to_be_checked()
        expect(page.locator("#forge-option")).to_be_visible()
        assert len(submissions) == 1
        page.check("#forge-replay")
        page.click("#generate")
        expect(runner).to_have_attribute("data-pixel", "1")
        page.clock.run_for(40)
        expect(film).to_be_visible()
        page.keyboard.press("Escape")
        expect(film).to_have_count(0)
        check_state("ready")
        expect(play).to_be_focused()
        assert len(submissions) == 2 and not errors, errors
        # An idempotent retry can return a completed image in the first reply.
        state["job"]["state"] = "failed"
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        expect(page.locator("#generate")).to_be_enabled()
        instant_result = True
        page.check("#forge-replay")
        page.click("#generate")
        expect(film).to_be_visible()
        expect(page.locator("#forge-replay")).not_to_be_checked()
        page.clock.fast_forward(4300)
        expect(film).to_have_count(0)
        expect(page.locator("#save-result")).to_be_visible()
        assert len(submissions) == 3 and not errors, errors
        return
    check_state("ready")
    assert number("#runner-score") == 0
    queued = heading.inner_text()
    page.clock.run_for(1500)
    # A click on a locator would scroll the game into view before starting.
    expect(runner).to_be_in_viewport(ratio=1)
    page.keyboard.press("Space")
    check_state("playing")
    state["job"]["state"] = "running"
    page.clock.run_for(800)
    expect(heading).not_to_have_text(queued)
    check_state("playing")
    score = number("#runner-score")
    assert score > 0

    page.keyboard.press("Shift+Tab")
    expect(pause).to_be_focused()
    page.keyboard.press("Enter")
    check_state("paused")
    # A single failed status check must not strand the player in the queue.
    fail_next_poll = True
    page.clock.run_for(2500)
    expect(page.locator("#issue")).to_contain_text("Нет связи")
    page.clock.run_for(5000)
    expect(page.locator("#issue")).to_be_empty()
    check_state("paused")
    assert number("#runner-score") == score
    page.keyboard.press("Enter")
    expect(play).to_be_focused()
    check_state("playing")
    page.clock.run_for(6000)
    check_state("over")
    best = number("#runner-best")
    assert best >= number("#runner-score") > score

    play.press("Space")
    check_state("playing")
    assert number("#runner-score") == 0 and number("#runner-best") == best
    page.clock.run_for(6000)
    check_state("over")
    play.press("Enter")
    check_state("playing")
    # Jump, then jump again in mid-air to clear the first obstacle.
    page.clock.run_for(1300)
    play.press("Space")
    page.clock.run_for(250)
    play.press("ArrowUp")
    page.clock.run_for(650)
    check_state("playing")
    assert number("#runner-score") > best
    assert len(submissions) == 1

    # Refresh the status immediately, before the next collision can end the run.
    state["job"]["state"] = "done"
    state["results"] = [state["job"]]
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator("#result .result-links")).to_be_visible()
    expect(runner).to_be_hidden()
    expect(runner).not_to_have_attribute("data-state", "playing")
    page.keyboard.press("Space")
    expect(page.locator("#result p")).to_be_focused()
    stopped = number("#runner-score")
    page.clock.run_for(3000)
    assert number("#runner-score") == stopped
    expect(page.locator("#result img")).to_be_in_viewport(ratio=1)
    page.keyboard.press("Tab")
    expect(page.locator("#save-result")).to_be_focused()

    page.click("#generate")
    expect(heading).to_contain_text("очереди")
    check_state("ready")
    assert len(submissions) == 2
    play.press("ArrowUp")
    check_state("playing")
    state["job"].update(state="failed", error="Тестовая ошибка")
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator("#issue")).to_have_text("Тестовая ошибка")
    expect(page.locator("#issue")).to_be_focused()
    expect(page.locator("#issue")).to_be_in_viewport(ratio=1)
    expect(runner).to_be_hidden()
    expect(runner).not_to_have_attribute("data-state", "playing")
    expect(page.locator("#waiting")).to_be_hidden()
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        with browser.new_page(viewport={"width": 390, "height": 844}) as page:
            check(page, first_visit=True)
            print("First generation, loss, reveal and replay OK")
        for width, height in ((320, 700), (667, 375), (844, 390), (1360, 940)):
            page = browser.new_page(
                viewport={"width": width, "height": height},
                has_touch=width < 900,
                is_mobile=width < 900,
            )
            page.set_default_timeout(5000)
            check(page)
            print(f"Runner OK at {width}×{height}")
            page.close()
        browser.close()
