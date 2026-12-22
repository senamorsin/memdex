"""Verify LAN image copy with Playwright's isolated Chromium headless shell.

    python -m experiments.copy_check http://192.168.1.10:8731/

Requires optional Playwright and its matching chromium-headless-shell.
"""

import argparse
import os

from playwright.sync_api import sync_playwright


def check_copy(page, previous):
    page.wait_for_function(
        """previous => {
            const image = document.querySelector('#viewer .image img')
            return image.complete && image.naturalWidth && image.currentSrc !== previous
                && image.currentSrc === document.querySelector('#download').href
        }""",
        arg=previous,
    )
    url, width, height = page.locator("#viewer .image img").evaluate(
        "img => [img.currentSrc, img.naturalWidth, img.naturalHeight]"
    )
    page.locator("#copy").click()
    page.locator("#copy:enabled").wait_for()
    page.evaluate("""() => {
        const target = document.createElement('div')
        target.contentEditable = 'true'
        document.querySelector('#viewer').append(target)
        target.focus()
        window.pasted = null
        target.onpaste = async event => {
            event.preventDefault()
            const data = event.clipboardData
            const file = Array.from(data.files).find(f => f.type === 'image/png')
            target.remove()
            if (!file) {
                window.pasted = {types: Array.from(data.types)}
                return
            }
            const bitmap = await createImageBitmap(file)
            window.pasted = [file.type, bitmap.width, bitmap.height]
            bitmap.close()
        }
    }""")
    page.keyboard.press("Control+v")
    actual = page.wait_for_function("() => window.pasted", timeout=5000).json_value()
    assert actual == ["image/png", width, height], (url, width, height, actual)
    print(f"Pasted image/png {width}×{height}")
    return url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Memdex HTTP root on the private Wi-Fi address")
    args = parser.parse_args()
    # No channel or executable override. The headless shell uses its own clipboard.
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS"):
        env.pop(key, None)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, env=env, args=["--ozone-platform=headless"]
        )
        page = browser.new_page()
        page.goto(args.url)
        assert page.evaluate("location.protocol === 'http:' && !isSecureContext")
        page.locator("main section[aria-busy=false]").wait_for(state="attached")
        assert not page.locator(".card").count()
        page.locator(".intro nav button[data-example]").first.click()
        page.locator(".card").first.click()
        first = check_copy(page, "")
        page.locator("#next").click()
        check_copy(page, first)
        browser.close()


if __name__ == "__main__":
    main()
