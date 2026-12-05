#!/usr/bin/env python3
"""N concurrent streamed chat requests against the running server (stdlib only).

Start the server with MAX_BATCH_SIZE at or above --n, then:

    python3 scripts/bench_concurrency.py --n 4

Per round, all client-side, using the form completion_tokens / (end - first token):
  per_stream_tok_s_client[i] = completion_tokens_i / (t_end_i - t_first_token_i)
  total_tok_s_client         = sum(completion_tokens_i) / (max t_end_i - min t_first_token_i)
  per_stream_tok_s_server[i] = usage.completion_tokens_per_sec from that stream's usage block (cross-check)

Server values that are not finite numbers are kept as null and left out of the totals.
The server address defaults to HOST and PORT from the environment (scripts/env.sh sets both).
"""
import argparse
import json
import math
import os
import statistics
import threading
import time
import urllib.request

# Three short prompts, then a fourth; stream i of round r sends PROMPTS[(i + r) % 4].
# A stream whose decode window is shorter than this has no meaningful rate and is left out.
MIN_DECODE_WINDOW_S = 0.05

PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three unit tests.",
    "Explain how DNS caching works, from the stub resolver to the authoritative server, in about 250 words.",
    "Write a systemd unit file for a Python web service with automatic restart, then explain each directive.",
    "Describe how a transistor amplifies a signal, then give a worked example with numbers.",
]


def headers(key):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def num(v):
    """A finite float, or None."""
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


def one(base, model, prompt, max_tokens, key, out, i, gate):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    gate.wait()
    t0 = time.time()
    ttft, usage, err = None, None, None
    try:
        req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), headers(key))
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
                    if ((d.get("content") or "") + (d.get("reasoning_content") or "")) and ttft is None:
                        ttft = time.time()
    except Exception as e:
        err = repr(e)[:200]
    t1 = time.time()
    u = usage or {}
    out[i] = {"t0": t0, "ttft": ttft, "t1": t1, "n": count(u.get("completion_tokens")),
              "server_tps": num(u.get("completion_tokens_per_sec")), "err": err}


def main():
    default_base = f"http://{os.environ.get('HOST', '127.0.0.1')}:{os.environ.get('PORT', '8000')}/v1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=default_base)
    ap.add_argument("--model", default=os.environ.get("PACK_NAME", "Qwen4-35B-A3B-SAGE-REXL3-3.27bpw"))
    ap.add_argument("--n", type=int, default=1, help="streams started together")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--key", default=os.environ.get("TABBY_API_KEY"))
    a = ap.parse_args()

    totals = []
    for rep in range(a.repeats):
        out = [None] * a.n
        gate = threading.Event()
        threads = [threading.Thread(target=one, args=(a.base, a.model, PROMPTS[(i + rep) % len(PROMPTS)],
                                                      a.max_tokens, a.key, out, i, gate)) for i in range(a.n)]
        for t in threads:
            t.start()
        gate.set()
        for t in threads:
            t.join()
        ok = [o for o in out if o and o["n"] and o["ttft"] and (o["t1"] - o["ttft"]) >= MIN_DECODE_WINDOW_S]
        rec = {"tag": a.tag, "n": a.n, "rep": rep, "ok": len(ok),
               "errs": [o["err"] for o in out if o and o["err"]]}
        if ok:
            window = max(o["t1"] for o in ok) - min(o["ttft"] for o in ok)
            rec["total_tok_s_client"] = round(sum(o["n"] for o in ok) / window, 2) if window > 0 else None
            rec["per_stream_tok_s_client"] = [round(o["n"] / max(o["t1"] - o["ttft"], 1e-9), 2) for o in ok]
            rec["per_stream_tok_s_server"] = [o["server_tps"] for o in ok]
            rec["ttft_s"] = [round(o["ttft"] - o["t0"], 2) for o in ok]
            rec["tokens"] = [o["n"] for o in ok]
            if rec["total_tok_s_client"]:
                totals.append(rec["total_tok_s_client"])
        print("CONC " + json.dumps(rec), flush=True)
    if totals:
        print(f"SUMMARY n={a.n} {a.tag}: aggregate client tok/s median {statistics.median(totals):.1f}, "
              f"min {min(totals):.1f}, max {max(totals):.1f} over {len(totals)} rounds")
    else:
        print(f"SUMMARY n={a.n} {a.tag}: no round produced a numeric total")


if __name__ == "__main__":
    main()
