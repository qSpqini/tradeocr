from __future__ import annotations

import argparse
from pathlib import Path
import requests

parser = argparse.ArgumentParser()
parser.add_argument("image", type=Path)
parser.add_argument("--url", required=True, help="https://YOUR-SERVICE.onrender.com")
parser.add_argument("--api-key", default="")
args = parser.parse_args()

headers = {}
if args.api_key:
    headers["Authorization"] = f"Bearer {args.api_key}"

with args.image.open("rb") as f:
    response = requests.post(
        args.url.rstrip("/") + "/ocr",
        headers=headers,
        files={"image": (args.image.name, f, "image/png")},
        timeout=180,
    )

print(response.status_code)
print(response.text)
