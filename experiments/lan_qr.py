"""Generate a QR code locally. Example: python experiments/lan_qr.py http://10.82.2.164:8731/"""

import argparse
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from reportlab.graphics.barcode.qrencoder import QRCode, QRErrorCorrectLevel

OUTPUT = Path(__file__).resolve().parents[1] / "results/lan/memdex-qr.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Absolute URL of the Memdex site")
    args = parser.parse_args()
    url = urlsplit(args.url)
    if url.scheme not in ("http", "https") or not url.hostname:
        parser.error("Expected an absolute HTTP or HTTPS URL")

    image = make_qr(args.url, scale=20)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT)
    print(OUTPUT)


def make_qr(url, scale=10):
    qr = QRCode(None, QRErrorCorrectLevel.H)
    qr.addData(url)
    qr.make()
    modules = qr.getModuleCount()
    border = 4
    side = (modules + 2 * border) * scale
    image = Image.new("1", (side, side), 1)
    for row in range(modules):
        for col in range(modules):
            if qr.isDark(row, col):
                x, y = (col + border) * scale, (row + border) * scale
                image.paste(0, (x, y, x + scale, y + scale))
    return image


if __name__ == "__main__":
    main()
