import json, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:8080"
payload = {
    "model": "Qwen4-35B-A3B",
    "messages": [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "用三句话解释 MoE 模型为什么在 12GB 显存上需要专家缓存分层，并给出一条可量化的验收判据。"}
    ],
    "max_tokens": 300,
    "temperature": 0.2,
}

ready = False
for i in range(60):
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            body = r.read().decode("utf-8", "ignore")
            if r.status == 200:
                ready = True
                print("READY", body[:200])
                break
    except Exception as e:
        pass
    time.sleep(2)

if not ready:
    print("NOT_READY")
    raise SystemExit(1)

for idx in (1, 2):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        u = d.get("usage", {})
        out = d.get("choices", [{}])[0].get("message", {}).get("content", "")
        print(f"REQ{idx} wall={dt:.2f}s prompt={u.get('prompt_tokens')} out={u.get('completion_tokens')} tps={u.get('completion_tokens',0)/dt:.2f}")
        print("TEXT:", out[:300].replace("\n", " "))
    except urllib.error.HTTPError as e:
        print(f"REQ{idx} HTTP_ERROR", e.code, e.read().decode("utf-8", "ignore")[:500])
    except Exception as e:
        print(f"REQ{idx} ERROR", type(e).__name__, str(e)[:300])
