import argparse
from pathlib import Path
import requests

p = argparse.ArgumentParser()
p.add_argument("image", type=Path)
p.add_argument("--url", required=True)
p.add_argument("--api-key", default="")
args = p.parse_args()

headers = {}
if args.api_key:
    headers["Authorization"] = f"Bearer {args.api_key}"

s = requests.Session()
s.trust_env = False

with args.image.open("rb") as f:
    r = s.post(
        args.url.rstrip("/") + "/ocr",
        headers=headers,
        files={"image": (args.image.name, f, "image/png")},
        timeout=120,
    )

print(r.status_code)
print(r.text)
