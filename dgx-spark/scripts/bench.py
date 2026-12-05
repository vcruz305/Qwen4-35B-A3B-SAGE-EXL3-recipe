#!/usr/bin/env python3
"""Single-stream speed check against the running server (stdlib only).

Each prompt is sent streamed, one request at a time, at --temperature (0 = greedy, the default).
Every request gives two rates, and both are printed:

  client  completion_tokens / (total_dt - ttft). completion_tokens is the server's usage count; the
          window is the client's own clock from the first streamed token to the end of the stream.
          This is the headline number. Streamed chunks are never counted.
  server  usage.completion_tokens_per_sec from the server's counters. A cross-check only.

Any value the server reports that is not a finite number (for example the string "Indeterminate") is
kept as null in the per-request rows and left out of every aggregate.

    python3 scripts/bench.py                        3 short prompts x 4 repeats, 300 new tokens each
    python3 scripts/bench.py --prompt-tokens 8000   also one long-prompt request per value
    python3 scripts/bench.py --json out.json        every request as JSON

The server address defaults to HOST and PORT from the environment (scripts/env.sh sets both).
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request

# Three short prompts, fixed text, run in this order for every repeat.
PROMPTS = {
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three unit tests.",
    "prose": "Explain how DNS caching works, from the stub resolver to the authoritative server, in about 250 words.",
    "devops": "Write a systemd unit file for a Python web service with automatic restart, then explain each directive.",
}
# A decode window shorter than this cannot give a meaningful rate; such a request has no client rate.
MIN_DECODE_WINDOW_S = 0.05
WORDS = ("harbor", "copper", "lantern", "meadow", "quartz", "willow", "ember", "falcon", "garnet", "isle")


def headers(key):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def num(v):
    """A finite float, or None. Booleans, non-numeric strings, NaN and infinities all give None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def count(v):
    """A non-negative whole number, or None."""
    f = num(v)
    if f is None or f < 0 or f != int(f):
        return None
    return int(f)


def fmt(v, spec=".1f"):
    return "n/a" if v is None else format(v, spec)


def long_prompt(base, n_tokens, nonce, key):
    # Varied filler with a per-run nonce up front, so a rerun cannot be answered from a prompt cache.
    # The length is checked with the server's own tokenizer.
    lines, i = [f"Run id {nonce}. Reference log follows."], 0
    while True:
        lines.append(f"Entry {i}: the {WORDS[i % 10]} team moved item {i * 7919 % 100003} to bay {i % 97} at step {i * 31 % 1009}.")
        i += 1
        if i % 200 == 0:
            text = "\n".join(lines)
            req = urllib.request.Request(base + "/token/encode", json.dumps({"text": text}).encode(), headers(key))
            length = count(json.load(urllib.request.urlopen(req, timeout=300)).get("length"))
            if length is None:
                raise RuntimeError("token/encode returned no usable length")
            if length >= n_tokens:
                return text + "\n\nSummarize the pattern in the log above in three sentences."


def run(base, model, prompt, max_tokens, key, temperature=0.0):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), headers(key))
    t0 = time.time()
    ttft, usage, finish, chars = None, None, None, 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.time() - t0
                chars += len(piece)
                finish = ch.get("finish_reason") or finish
    total_dt = time.time() - t0
    u = usage or {}
    n = count(u.get("completion_tokens"))
    decode_dt = (total_dt - ttft) if ttft is not None else None
    client = (n / decode_dt) if (n and decode_dt and decode_dt >= MIN_DECODE_WINDOW_S) else None
    return {
        "prompt_tokens": count(u.get("prompt_tokens")),
        "completion_tokens": n,
        "client_decode_tok_s": round(client, 2) if client else None,
        "server_decode_tok_s": num(u.get("completion_tokens_per_sec")),
        "server_prefill_tok_s": num(u.get("prompt_tokens_per_sec")),
        "client_ttft_s": round(ttft, 3) if ttft is not None else None,
        "client_total_s": round(total_dt, 3),
        "client_decode_window_s": round(decode_dt, 3) if decode_dt else None,
        "finish_reason": finish,
        "chars": chars,
    }


def summarize(rows, temperature):
    """Print aggregates over numeric values only. Returns the number of short requests with a client rate."""
    short = [r for r in rows if r["name"] in PROMPTS]
    rated = 0
    for label, key in (("client completion_tokens/(total_dt-ttft)", "client_decode_tok_s"),
                       ("server usage.completion_tokens_per_sec", "server_decode_tok_s")):
        vals = [v for v in (num(r.get(key)) for r in short) if v is not None]
        if key == "client_decode_tok_s":
            rated = len(vals)
        if vals:
            print(f"SUMMARY temperature {temperature:g}, {len(vals)} short requests, {label}: "
                  f"median {statistics.median(vals):.1f}, min {min(vals):.1f}, max {max(vals):.1f}")
        else:
            print(f"SUMMARY temperature {temperature:g}, {label}: no numeric values")
        for name in PROMPTS:
            pv = [v for v in (num(r.get(key)) for r in short if r["name"] == name) if v is not None]
            if pv:
                print(f"  {name:<8} median {statistics.median(pv):.1f} (n={len(pv)})")
    for r in rows:
        if r["name"] not in PROMPTS:
            print(f"SUMMARY {r['name']}: prompt_tokens={fmt(r['prompt_tokens'], 'd')} "
                  f"prefill server={fmt(r['server_prefill_tok_s'])} decode client={fmt(r['client_decode_tok_s'])} "
                  f"server={fmt(r['server_decode_tok_s'])} ttft_s={fmt(r['client_ttft_s'], '.3f')}")
    return rated


def main():
    default_base = f"http://{os.environ.get('HOST', '127.0.0.1')}:{os.environ.get('PORT', '8000')}/v1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=default_base)
    ap.add_argument("--model", default=os.environ.get("PACK_NAME", "Qwen4-35B-A3B-SAGE-REXL3-4.65bpw"))
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default); 1 = sampling at temperature 1")
    ap.add_argument("--prompt-tokens", type=int, nargs="*", default=[], help="also send one filler prompt of about each length")
    ap.add_argument("--key", default=os.environ.get("TABBY_API_KEY"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    try:
        run(a.base, a.model, "Say hi.", 16, a.key)  # warm-up, not reported
        rows = []
        for rep in range(a.repeats):
            for name, prompt in PROMPTS.items():
                r = run(a.base, a.model, prompt, a.max_tokens, a.key, a.temperature)
                r.update(name=name, rep=rep)
                rows.append(r)
                print(json.dumps(r), flush=True)
        for n_tok in a.prompt_tokens:
            text = long_prompt(a.base, n_tok, int(time.time()), a.key)
            r = run(a.base, a.model, text, a.max_tokens, a.key, a.temperature)
            r.update(name=f"long-{n_tok}", rep=0)
            rows.append(r)
            print(json.dumps(r), flush=True)
    except Exception as e:  # network, HTTP or JSON failure
        print(f"BENCH FAIL: {e!r}", file=sys.stderr)
        sys.exit(1)
    rated = summarize(rows, a.temperature)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    if rated == 0:
        print("BENCH FAIL: no short request produced a numeric client rate", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
