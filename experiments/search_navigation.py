"""Playwright checks for search and favourites. All requests are intercepted locally."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

WEB = Path(__file__).resolve().parents[1] / "web"
HOME = "http://memdex.test/"
CATS = '["topics","cats"]'


def check(page):
    searches, errors, unavailable = [], [], set()
    delayed_info = []
    cold_start = page.viewport_size["width"] < 500
    metadata = {"scope": "mock", "count": 40}
    options = [
        {"key": "emotion", "value": "joy", "count": 20},
        {"key": "emotion", "value": "rare", "count": 2},
        {"key": "topics", "value": "cats", "count": 20},
    ]
    rows = [
        {
            "id": str(i),
            "image": f"/image/{i}",
            "width": 768,
            "height": 768,
            "facets": {"topics": ["cats" if i % 2 else "dogs"]},
        }
        for i in range(1, 41)
    ]

    def serve(route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/":
            return route.fulfill(path=WEB / "index.html")
        if path.startswith("/ui/"):
            return route.fulfill(path=WEB / path[1:])
        if path.startswith("/image/"):
            return route.fulfill(path=WEB / "ui/mandarin-cat.png")
        if path == "/api/account":
            return route.fulfill(
                json={"user": None, "favorites": [], "achievements": []}
            )
        if path == "/api/info":
            if cold_start and not delayed_info:
                delayed_info.append(route)
                return
            return route.fulfill(json={**metadata, "tag_options": options})
        if path == "/api/search":
            params = parse_qs(url.query)
            searches.append(params["q"][0])
            results = rows if searches[-1] == "first" else rows[::-1]
            if params.get("emotion") == ["joy"]:
                results = results[:20]
            elif params.get("emotion") == ["rare"]:
                results = [rows[1], rows[3]]
            return route.fulfill(json={"items": results})
        if path.startswith("/api/meme/"):
            key = path.split("/")[-1]
            if key in unavailable:
                return route.fulfill(status=404, json={})
            return route.fulfill(json=rows[int(key) - 1])
        route.abort()

    page.route("**/*", serve)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(HOME, wait_until="domcontentloaded")
    if cold_start:
        # A visitor can change channels while the server is still sending
        # metadata, before the first view URL has been set up.
        page.locator(".modes label").nth(1).click()
        assert parse_qs(urlsplit(page.url).query)["mode"] == ["image"]
        page.locator(".modes label").first.click()
        assert "mode" not in parse_qs(urlsplit(page.url).query)
    else:
        page.wait_for_selector("#status:not(:empty)")
        expect(page.locator("#query-notice")).to_be_hidden()
        expect(page.locator("main > footer")).to_be_hidden()
        page.click(".catalogue-about")
        about = page.locator("#catalogue-info")
        expect(about).to_contain_text("Не вводите личные данные")
        expect(about.locator('a[href="/experiments"]')).to_be_visible()
        page.keyboard.press("Escape")
        expect(about).to_be_hidden()
    query = page.locator("#query")
    cards = page.locator(".card")
    expect(cards).to_have_count(0)
    assert not searches
    query.fill("first")
    query.press("Enter")
    if cold_start:
        # A real first visit needs no preview URL, even before /api/info resolves.
        assert delayed_info
        delayed_info[0].fulfill(json={**metadata, "tag_options": options})
    film = page.locator("#mdx-trip")
    expect(film).to_be_visible()
    page.keyboard.press("Escape")
    expect(film).to_have_count(0)
    expect(page.locator("#mdx-replay input")).not_to_be_checked()
    expect(cards).to_have_count(12)
    expect(page.locator(".feed-stage")).to_be_hidden()
    expect(page.locator("#query-notice")).to_be_visible()
    assert searches == ["first"]
    page.locator(".mark").first.click()
    cards.first.click()
    page.wait_for_selector("#viewer[open]")
    page.evaluate("""() => {
        for (let i=0; i<11; i++) document.querySelector('#next').click()
    }""")
    expect(page.locator("#like")).to_have_attribute("data-id", "12")
    page.click("#close")
    expect(cards.last).to_be_focused()
    expect(cards.last).to_be_in_viewport()

    page.select_option("#facet-filter", CATS)
    page.click("#page-next")
    expect(cards).to_have_count(8)
    query.fill("unfinished")
    page.click("#favorites")
    expect(cards).to_have_count(1)
    page.click("#back")
    expect(cards).to_have_count(8)
    expect(query).to_have_value("unfinished")
    assert searches == ["first"]

    page.select_option("#emotion-filter", "joy")
    expect(cards).to_have_count(10)
    page.locator(".modes label").nth(1).click()
    expect(cards).to_have_count(10)
    expect(query).to_have_value("unfinished")
    assert searches == ["first"] * 3
    page.select_option("#emotion-filter", "rare")
    expect(page.locator("#empty")).to_be_visible()
    expect(page.locator("#facet-filter")).to_have_value(CATS)
    page.click("#empty button")
    expect(cards).to_have_count(2)
    page.select_option("#emotion-filter", "")
    query.fill("second")
    query.press("Enter")
    expect(page.locator(".mark").first).to_have_attribute("data-id", "40")
    expect(film).to_have_count(0)
    assert "unfinished" not in searches

    page.goto(HOME + "?meme=1#saved")
    page.click("#like")
    page.click("#close")
    expect(page.locator("#empty")).to_be_visible()
    expect(cards).to_have_count(0)
    page.click("#toast button")
    expect(cards).to_have_count(1)
    unavailable.add("1")
    page.reload()
    expect(page.locator("#empty")).to_be_visible()
    expect(cards).to_have_count(0)

    unavailable.clear()
    page.evaluate(
        """ids => localStorage.setItem('memdex:saved:mock', JSON.stringify(ids))""",
        [row["id"] for row in rows[:13]],
    )
    page.reload()
    expect(cards).to_have_count(12)
    cards.last.click()
    page.click("#like")
    page.click("#next")
    expect(page.locator("#like")).to_have_attribute("data-id", "13")
    page.click("#close")
    expect(cards).to_have_count(12)
    expect(cards.last).to_be_focused()
    expect(page.locator(".mark").last).to_have_attribute("data-id", "13")

    # Give the home page a long scroll range without a recommendation backend.
    page.goto(HOME, wait_until="domcontentloaded")
    page.wait_for_selector("#status:not(:empty)")
    page.wait_for_selector('main section[aria-busy="false"]', state="attached")
    # Let the initial restorePosition finish its two layout frames first.
    page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    page.add_style_tag(content="body.home main {min-height: 4500px}")
    page.evaluate("window.scrollTo(0, 1300)")
    page.wait_for_function(
        """() => document.querySelector('.feed-up').classList.contains('ready')"""
    )
    rolls = page.locator(".feed-roll")
    expect(rolls).to_have_count(2)
    page.wait_for_function(
        """() => [...document.querySelectorAll('.feed-roll')].every(e =>
           new DOMMatrix(getComputedStyle(e).transform).m42 < -10)"""
    )
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.emulate_media(reduced_motion="reduce")
    page.wait_for_function(
        """() => [...document.querySelectorAll('.feed-roll')].every(e =>
           new DOMMatrix(getComputedStyle(e).transform).m42 === 0)"""
    )
    if cold_start:
        expect(page.locator(".feed-up")).to_be_hidden()
        page.click("#home-link")
    else:
        page.click(".feed-up")
        page.wait_for_function("window.scrollY === 0")
    expect(query).to_be_focused()
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (390, 1280):
            context = browser.new_context(
                viewport={"width": width, "height": 760},
                has_touch=width < 500,
                is_mobile=width < 500,
                service_workers="block",
            )
            check(context.new_page())
            print(f"Search navigation and favourites at {width}px OK")
            context.close()
        browser.close()
