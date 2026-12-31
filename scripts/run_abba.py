import os, re, json, subprocess, time, psutil

ROOT = r"C:/Users/tang/WorkBuddy/2026-12-17-10-58-09/bench-12gb"
BENCH = r"D:/basalt/basalt-v0.8.0-windows-x64/bin/basalt-bench.exe"
MODEL = r"D:/basalt/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt"
OUT = os.path.join(ROOT, "abba")
os.makedirs(OUT, exist_ok=True)

ARMS = {
    "A_old256k": ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
                  "--vram-reserve-mib", "700", "--resident-budget-gib", "7", "--ram-reserve-mib", "1024"],
    "B_new12gb": ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
                  "--vram-reserve-mib", "300", "--resident-budget-gib", "9", "--ram-reserve-mib", "512"],
}
SEQUENCE = ["A_old256k", "B_new12gb", "B_new12gb", "A_old256k"]

def gpu_state():
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return p.stdout.strip()
    except Exception as e:
        return str(e)

def parse(s):
    d = {}
    m = re.search(r"warning:\s*(\d+)\s*experts on SSD\s*\(([\d.]+)\s*GiB\)", s)
    if m: d["ssd_experts"], d["ssd_gib"] = int(m.group(1)), float(m.group(2))
    m = re.search(r"loading\s*([\d.]+)\s*GiB", s)
    if m: d["loaded_gib"] = float(m.group(1))
    for task, tps, acc, dl in re.findall(r"\|\s*tg\s+(\w+)\s*\|\s*([\d.]+)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|", s):
        d[task] = {"tps": float(tps), "accept": None if acc == "-" else float(acc),
                   "draft_len": None if dl == "-" else float(dl)}
    return d

rows = []
for i, name in enumerate(SEQUENCE, 1):
    cmd = [BENCH, "--model", MODEL, "--seed", "1234", "-t", "conv,struct,prose", "--ple-io", "direct"] + ARMS[name]
    pre = {"ram_avail_gb": round(psutil.virtual_memory().available/1024**3, 2), "gpu": gpu_state()}
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=900)
    s = (p.stdout or "") + "\n=== STDERR ===\n" + (p.stderr or "")
    open(os.path.join(OUT, f"step{i}_{name}.log"), "w", encoding="utf-8").write(s)
    d = parse(s); d["step"] = i; d["arm"] = name; d["rc"] = p.returncode
    d["sec"] = round(time.time() - t0, 1); d["before"] = pre; d["after"] = {"ram_avail_gb": round(psutil.virtual_memory().available/1024**3, 2), "gpu": gpu_state()}
    rows.append(d)
    print(i, name, json.dumps(d, ensure_ascii=False), flush=True)
    open(os.path.join(OUT, "abba.json"), "w", encoding="utf-8").write(json.dumps(rows, ensure_ascii=False, indent=2))
print("ALL DONE", flush=True)
