import sys
import time
from pathlib import Path

import httpx

c = httpx.Client(base_url="http://127.0.0.1:18088", timeout=900, trust_env=False)
for _ in range(2400):
    if Path("/di/logs/n" + sys.argv[1] + ".rc").exists():
        raise SystemExit("engine exited")
    try:
        if c.get("/ready", timeout=3).is_success:
            break
    except httpx.HTTPError:
        pass
    time.sleep(2)
else:
    raise SystemExit("startup deadline")
print(c.get("/ready").text)
name = c.get("/v1/models").json()["data"][0]["id"]
for s in ("What is the capital of France? Answer in one word.", "请用中文写出三种水果的名字。"):
    start = time.monotonic()
    r = c.post(
        "/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": s}], "temperature": 0, "max_tokens": 48}
    )
    print(r.status_code, r.text[:1050], time.monotonic() - start, flush=True)
    r.raise_for_status()
    assert r.json()["usage"]["completion_tokens"] > 1
