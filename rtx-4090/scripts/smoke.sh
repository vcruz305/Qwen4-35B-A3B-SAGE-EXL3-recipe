#!/usr/bin/env bash
# One chat request. The serve counts as up only if the reply is clean: HTTP 200, finish_reason=stop,
# "Paris" in the content, and none of the Qwen4 control markers in it.
#   bash scripts/smoke.sh    prints SMOKE PASS or SMOKE FAIL; exit status 0 or 1
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

body=$(mktemp "${TMPDIR:-/tmp}/smoke.XXXXXX")
trap 'rm -f "$body"' EXIT
code=$(api_curl -s -m 180 -o "$body" -w '%{http_code}' "http://$HOST:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' -d '{
  "model": "'"$PACK_NAME"'",
  "messages": [{"role": "user", "content": "What is the capital of France? Answer with the city name only."}],
  "max_tokens": 400, "temperature": 0
}' || true)

python3 - "$code" "$body" "$PACK_NAME" <<'PY'
import json, sys
code, path, model = sys.argv[1], sys.argv[2], sys.argv[3]
LEAKED_MARKERS = ("<|im_start|>", "<|im_end|>", "<tool_call>", "<think>", "</think>")
raw = open(path, encoding="utf-8", errors="replace").read()
if code != "200":
    print(f"SMOKE FAIL: HTTP {code}: {raw[:300]!r}")
    sys.exit(1)
try:
    choice = json.loads(raw)["choices"][0]
except Exception as e:
    print(f"SMOKE FAIL: no completion in the response: {e}: {raw[:300]!r}")
    sys.exit(1)
text = ((choice.get("message") or {}).get("content") or "").strip()
finish = choice.get("finish_reason")
leaked = [m for m in LEAKED_MARKERS if m in text]
if finish == "stop" and "Paris" in text and not leaked:
    print(f"SMOKE PASS: model={model} answer={text[:60]!r} finish_reason=stop http=200 leaked_markers=0")
    sys.exit(0)
print(f"SMOKE FAIL: finish_reason={finish!r} leaked={leaked} content={text[:200]!r}")
sys.exit(1)
PY
