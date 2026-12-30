"""Wait for the prefill HTTP API and verify single-token output and refusal of decode."""
import argparse
import json
import os
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081, choices=(18080, 18081))
    parser.add_argument("--rc", type=Path)
    args = parser.parse_args()
    deadline = time.monotonic() + 3600
    key = os.getenv("DEEPINFER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", headers=headers, timeout=900, trust_env=False) as client:
        while time.monotonic() < deadline:
            if args.rc and args.rc.exists():
                raise SystemExit("Server has exited")
            try:
                if client.get("/ready", timeout=3).is_success:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            raise SystemExit("Startup timeout")
        name = client.get("/v1/models").raise_for_status().json()["data"][0]["id"]
        for prompt in ("1 + 1 =", "The capital of France is"):
            body = dict(model=name, prompt=prompt, temperature=0, max_tokens=1)
            res = client.post("/v1/completions", json=body).raise_for_status().json()
            text = res["choices"][0]["text"]
            print(json.dumps({"model": name, "prompt": prompt, "output": text, "usage": res["usage"]}), flush=True)
            assert res["usage"]["completion_tokens"] == 1 and text
            if "France" in prompt:
                assert "paris" in text.lower()
        refusal = client.post("/v1/completions", json={"model": name, "prompt": "Hello", "max_tokens": 2})
        assert refusal.status_code == 400, refusal.status_code
        print("PASS prefill-only", flush=True)


if __name__ == "__main__":
    main()
