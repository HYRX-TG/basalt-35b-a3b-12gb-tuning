import os, re, json, shutil, subprocess, time, glob

ROOT = r"C:/Users/tang/WorkBuddy/2026-12-17-10-58-09/bench-12gb"
BENCH = r"D:/basalt/basalt-v0.8.0-windows-x64/bin/basalt-bench.exe"
MODEL = r"D:/basalt/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt"
OUT = os.path.join(ROOT, "controlled")
os.makedirs(OUT, exist_ok=True)

ARMS = [
    ("C0_old256k", "旧 256K 档 reserve700 / RAM预算7G / ram-reserve1024",
     ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
      "--vram-reserve-mib", "700", "--resident-budget-gib", "7", "--ram-reserve-mib", "1024"]),
    ("C1_new12gb", "新 bat 推荐档 reserve300 / RAM预算9G / ram-reserve512",
     ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
      "--vram-reserve-mib", "300", "--resident-budget-gib", "9", "--ram-reserve-mib", "512"]),
    ("C2_ram11", "内存加码 RAM预算11G / ram-reserve256",
     ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
      "--vram-reserve-mib", "300", "--resident-budget-gib", "11", "--ram-reserve-mib", "256"]),
    ("C3_nostream16k", "关 KV streaming（16K 上下文）",
     ["--kv", "int8", "--kv-resident", "0", "--max-context", "16384",
      "--vram-reserve-mib", "300", "--resident-budget-gib", "9", "--ram-reserve-mib", "512"]),
    ("C4_spec0", "关闭投机解码 --spec 0",
     ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
      "--vram-reserve-mib", "300", "--resident-budget-gib", "9", "--ram-reserve-mib", "512", "--spec", "0"]),
]

def parse(s):
    d = {}
    for pat, key in [(r"warning:\s*(\d+)\s*experts on SSD\s*\(([\d.]+)\s*GiB\)", "ssd"),
                     (r"loading\s*([\d.]+)\s*GiB", "loaded")]:
        m = re.search(pat, s)
        if m:
            if key == "ssd": d["ssd_experts"], d["ssd_gib"] = int(m.group(1)), float(m.group(2))
            else: d["loaded_gib"] = float(m.group(1))
    for task, tps, acc, dl in re.findall(r"\|\s*tg\s+(\w+)\s*\|\s*([\d.]+)\s*\|\s*([-\d.]+)\s*\|\s*([-\d.]+)\s*\|", s):
        d[task] = {"tps": float(tps), "accept": None if acc == "-" else float(acc),
                   "draft_len": None if dl == "-" else float(dl)}
    m = re.search(r"engine ready in ([\d.]+)\s*s", s)
    if m: d["ready_s"] = float(m.group(1))
    return d

res = {}
before = set(glob.glob(r"C:/Users/tang/AppData/Local/Temp/basalt-bench-*/engine.log"))
for name, desc, extra in ARMS:
    cmd = [BENCH, "--model", MODEL, "--seed", "1234", "-t", "conv,struct,prose", "--ple-io", "direct"] + extra
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=900)
    s = (p.stdout or "") + "\n=== STDERR ===\n" + (p.stderr or "")
    open(os.path.join(OUT, name + ".log"), "w", encoding="utf-8").write(s)
    d = parse(s); d["desc"] = desc; d["rc"] = p.returncode; d["sec"] = round(time.time() - t0, 1)
    new_logs = set(glob.glob(r"C:/Users/tang/AppData/Local/Temp/basalt-bench-*/engine.log")) - before
    if new_logs:
        el = max(new_logs, key=os.path.getmtime)
        shutil.copy2(el, os.path.join(OUT, name + "_engine.log"))
        before.add(el)
    res[name] = d
    print(name, "rc", p.returncode, "sec", d["sec"], json.dumps(d, ensure_ascii=False), flush=True)
    open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8").write(json.dumps(res, ensure_ascii=False, indent=2))
print("ALL DONE", flush=True)
