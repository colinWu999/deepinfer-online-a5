"""Run the same deterministic English and Chinese smoke requests on either backend."""
import argparse
import json
import time
from pathlib import Path
import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, choices=[18088, 18090], default=18088)
    parser.add_argument("--rc", type=Path, help="Job exit marker inside the client container")
    parser.add_argument("--thinking-template", action="store_true", help="Use the vLLM-only template override")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    deadline = time.monotonic() + 3600
    with httpx.Client(base_url=base, timeout=900, trust_env=False) as client:
        while time.monotonic() < deadline:
            if args.rc and args.rc.exists():
                raise SystemExit("Server has exited")
            try:
                r = client.get("/v1/models", timeout=3)
                if r.is_success and r.json().get("data"):
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            raise SystemExit("Startup timeout")
        name = r.json()["data"][0]["id"]
        assert name == "DeepSeek-V4.1-Flash-1017"
        mode = {"chat_template_kwargs": {"enable_thinking": False}} if args.thinking_template else {"reasoning_effort": "none"}
        for question in ("What is the capital of France? Answer in one word.", "请用中文写出三种水果的名字。"):
            body = dict(
                model=name, messages=[{"role": "user", "content": question}], temperature=0, max_tokens=48, seed=42, **mode
            )
            start = time.monotonic()
            r = client.post("/v1/chat/completions", json=body)
            r.raise_for_status()
            item = r.json()
            choice = item["choices"][0]
            msg = choice["message"]
            text = msg.get("content") or ""
            print(
                json.dumps(
                    dict(
                        model=name, question=question, output=text, usage=item["usage"],
                        end=choice["finish_reason"], seconds=time.monotonic() - start,
                    ), ensure_ascii=False,
                ),
                flush=True,
            )
            assert text.strip() and not msg.get("reasoning") and not msg.get("reasoning_content")
            assert item["usage"]["completion_tokens"] >= 1 and choice["finish_reason"] in ("length", "stop")
            if "France" in question:
                assert "paris" in text.lower()
            else:
                assert any("\u4e00" <= c <= "\u9fff" for c in text)


if __name__ == "__main__":
    main()

