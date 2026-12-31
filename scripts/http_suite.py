import json, time, urllib.request, urllib.error, sys, statistics

BASE = "http://127.0.0.1:8080"
LOG = "C:/Users/tang/WorkBuddy/2026-12-17-10-58-09/bench-12gb/http_suite_results.json"

def wait_ready(limit=180):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False

def make_prompt(words):
    # repeat a coherent technical paragraph to reach approximate length
    seg = ("MoE 模型的专家缓存分层需要按路由频率排序，把热专家钉在显存与页锁定内存中，"
           "冷专家留在文件或走 PCIe；评估时必须固定提示集、控制变量并做同批交错对比，"
           "否则缓存命中率与草稿接受率的波动会淹没真实收益。")
    return (seg * max(1, words // 90))[:words]

CASES = [
    ("R1_short_300",    "用三句话解释 MoE 模型为什么在 12GB 显存上需要专家缓存分层，并给出一条可量化的验收判据。", 300),
    ("R2_short_800",    "详细解释投机解码的草稿接受率如何影响实际 decode 吞吐，并举例说明窗口大小的取舍。", 800),
    ("R3_mid_4k",       make_prompt(4000) + "\n请总结上面这段的技术要点，并给出三条可执行建议。", 300),
    ("R4_long_16k",     make_prompt(16000) + "\n请总结上面这段的技术要点，并给出三条可执行建议。", 300),
    ("R5_short_repeat", "用三句话解释 MoE 模型为什么在 12GB 显存上需要专家缓存分层，并给出一条可量化的验收判据。", 300),
]

if not wait_ready():
    print("NOT_READY"); sys.exit(1)

results = {}
for name, user, max_tokens in CASES:
    payload = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first = None
    chunks = 0
    timings = None
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    d = json.loads(data)
                except Exception:
                    continue
                if first is None and d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                    first = time.perf_counter() - t0
                chunks += 1
                if d.get("timings"): timings = d["timings"]
                if d.get("usage"): usage = d["usage"]
        wall = time.perf_counter() - t0
        out_tok = (usage or {}).get("completion_tokens") or (timings or {}).get("generated_tokens") or chunks
        rec = {
            "name": name, "wall_s": round(wall, 2), "ttft_s": round(first, 2) if first else None,
            "out_tokens": out_tok, "wall_tps": round(out_tok / wall, 1),
            "decode_tps": round(out_tok / (wall - first), 1) if first and wall > first else None,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "timings": timings,
        }
        results[name] = rec
        print(name, json.dumps(rec, ensure_ascii=False), flush=True)
    except Exception as e:
        results[name] = {"name": name, "error": str(e)[:300]}
        print(name, "ERROR", str(e)[:300], flush=True)
    with open(LOG, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

print("DONE", flush=True)
