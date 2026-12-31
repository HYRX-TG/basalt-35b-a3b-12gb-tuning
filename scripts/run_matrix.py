import os, sys, json, re, subprocess, time

ROOT = r"C:/Users/tang/WorkBuddy/2026-12-17-10-58-09/bench-12gb"
BENCH = r"D:/basalt/basalt-v0.8.0-windows-x64/bin/basalt-bench.exe"
MODEL = r"D:/basalt/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt"
ARMS = os.path.join(ROOT, "arms")
os.makedirs(ARMS, exist_ok=True)

COMMON = ["--model", MODEL, "--seed", "1234", "-t", "conv,struct,prose",
          "--ple-io", "direct"]

BASE = ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
        "--vram-reserve-mib", "300", "--resident-budget-gib", "9", "--ram-reserve-mib", "512"]

# (name, description, extra engine flags)
MATRIX = [
    ("M0_old256k", "旧 256K 档：reserve700 / RAM预算7G / ram-reserve1024",
     ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
      "--vram-reserve-mib", "700", "--resident-budget-gib", "7", "--ram-reserve-mib", "1024"]),
    ("M1_new12gb", "新 bat 推荐档：reserve300 / RAM预算9G / ram-reserve512", BASE),
    ("M2_ram11", "内存加码：RAM预算11G / ram-reserve256",
     ["--kv", "int8", "--kv-resident", "20480", "--max-context", "262144",
      "--vram-reserve-mib", "300", "--resident-budget-gib", "11", "--ram-reserve-mib", "256"]),
    ("M3_mmap", "回退 mmap 老路径（无页锁定 RAM 副本）", BASE + ["--mmap-experts"]),
    ("S0_spec0", "关闭投机解码 --spec 0", BASE + ["--spec", "0"]),
    ("S1_spec4", "小草稿窗口 --spec 4", BASE + ["--spec", "4"]),
    ("S3_spec12", "大草稿窗口 --spec 12", BASE + ["--spec", "12"]),
    ("K1_nvfp4", "4-bit KV（--kv nvfp4）",
     ["--kv", "nvfp4", "--kv-resident", "20480", "--max-context", "262144",
      "--vram-reserve-mib", "300", "--resident-budget-gib", "9", "--ram-reserve-mib", "512"]),
    ("K2_nostream", "关 KV streaming（仅 8K 上下文口径）",
     ["--kv", "int8", "--kv-resident", "0", "--max-context", "8192",
      "--vram-reserve-mib", "300", "--resident-budget-gib", "9", "--ram-reserve-mib", "512"]),
]

def run(cmd, out_path, timeout=900):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=timeout)
    s = (p.stdout or "") + "\n=== STDERR ===\n" + (p.stderr or "")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(s)
    return p.returncode, s, round(time.time() - t0, 1)

def parse(s):
    d = {}
    m = re.search(r"warning:\s*(\d+)\s*experts on SSD\s*\(([\d.]+)\s*GiB\)", s)
    if m:
        d["ssd_experts"] = int(m.group(1)); d["ssd_gib"] = float(m.group(2))
    m = re.search(r"RAM floor\s*([\d.]+)\s*GiB.*?([\d.]+)\s*GiB experts on SSD.*?RAM copy target\s*([\d.]+)\s*GiB", s)
    if m:
        d["ram_floor_gib"] = float(m.group(1)); d["ram_ssd_gib"] = float(m.group(2)); d["ram_copy_target_gib"] = float(m.group(3))
    m = re.search(r"expert cache\s*(\d+)\s*slots,\s*([\d.]+)\s*GiB", s)
    if m:
        d["vram_slots"] = int(m.group(1)); d["vram_gib"] = float(m.group(2))
    m = re.search(r"loading\s*([\d.]+)\s*GiB", s)
    if m:
        d["loaded_gib"] = float(m.group(1))
    m = re.search(r"power limit\s*(\d+)\s*W", s)
    if m:
        d["power_w"] = int(m.group(1))
    for task, tps, acc, dl in re.findall(r"\|\s*tg\s+(\w+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", s):
        d[task] = {"tps": float(tps), "accept": float(acc), "draft_len": float(dl)}
    m = re.search(r"prefill\s+(\d+)\s+tok/s", s)
    if m: d["prefill_tps"] = float(m.group(1))
    return d

results = {}
print("=== HARDWARE ===", flush=True)
rc, hw, sec = run([BENCH, "--hardware"], os.path.join(ARMS, "hardware.log"))
print("rc", rc, "sec", sec, flush=True)
print(hw.strip()[:2000], flush=True)

for name, desc, extra in MATRIX:
    cmd = [BENCH] + COMMON + extra
    out = os.path.join(ARMS, name + ".log")
    print("\n=== ARM", name, "|", desc, "===", flush=True)
    rc, s, sec = run(cmd, out)
    d = parse(s)
    d["desc"] = desc; d["rc"] = rc; d["sec"] = sec; d["cmd"] = " ".join(cmd)
    results[name] = d
    print("rc", rc, "sec", sec, "|", {
        k: d.get(k) for k in ("vram_slots", "ssd_experts", "ssd_gib", "loaded_gib", "conv", "struct", "prose")}, flush=True)
    with open(os.path.join(ARMS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

print("\nALL DONE", flush=True)
