"""Send two real HTTP requests and compare the replies to the saved local CPU evaluation."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REPORT = Path(__file__).resolve().parents[1] / "examples" / "gpt_rl" / "heldout_results.json"


def post(url, payload):
    req = Request(url, data=json.dumps(payload).encode(), method="POST",
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=60) as response:
            if response.status != 200 or response.headers.get_content_type() != "application/json":
                raise SystemExit(f"Expected HTTP 200 and application/json; got {response.status}, {response.headers.get('Content-Type')}")
            return json.load(response)
    except HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode(errors='replace')}") from error
    except URLError as error:
        raise SystemExit(f"Cannot connect to {url}: {error.reason}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8005")
    args = parser.parse_args()
    url = args.base_url.rstrip("/") + "/generate-text/rl"
    rows = json.loads(REPORT.read_text(encoding="utf-8"))["samples"]["refined"]
    for prompt in ("who is the count", "where is the ship"):
        row = next(r for r in rows if r["prompt"] == prompt)
        actual = post(url, {"prompt": prompt, "seed": row["seed"]})
        print(f"HTTP 200 | seed={actual['seed']} | format_ok={actual['format_ok']} | clean_ok={actual['clean_ok']}")
        print(f"  {prompt} -> {actual['reply']}")
        expected = {k: row[k] for k in ("seed", "reply", "format_ok", "clean_ok")}
        if any(actual.get(k) != v for k, v in expected.items()):
            raise SystemExit(f"Reply differs from the local held-out report. Expected: {expected}")
    print("Matched 2/2 saved replies.")


if __name__ == "__main__":
    main()
