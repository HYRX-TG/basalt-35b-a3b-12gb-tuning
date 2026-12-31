# Qwen4-35B-A3B on 12 GB VRAM: Host-Memory Tiering & ABBA Tuning

一套在 **12 GB 显存 + 31 GB 内存**的笔记本上，把 **Qwen4-35B-A3B（MoE，256K 上下文）** 从「能启动但卡顿」调到「稳态 95–111 tok/s」的实测工程。

全部数据来自本机真实运行，包含 **19 个参数臂矩阵 + 4 步 ABBA 交错对照 + 5 组 HTTP 端到端请求**，不是估算、不是外推。

---

## 1. 一句话结论

只改 3 个显存/内存预算参数，把 **SSD 冷专家从 2257 个（3.7 GiB）压到 812 个（1.3 GiB，−64%）**，在严格 ABBA 交错下取得 **conv +24.6% / struct +9.9% / prose +16.8%**；同一 prompt、同一 128-token 解码的 CLI 同口径对照从 **28.35 → 36.67 tok/s（+29.4%）**。

这属于推理优化中的**系统/部署层（host-memory tiering / expert residency）**，不改写模型、不手写 CUDA 核。

---

## 2. 硬件与软件环境

| 项 | 实测值 |
|---|---|
| GPU | NVIDIA RTX 5070 Ti Laptop, 12 GB, `sm_120` |
| CPU / 内存 | AMD Ryzen 9 9955HX (16C/32T), 31.18 GB RAM（测量时可用 18.3 GB） |
| 带宽基线 | CPU 内存读 55.7 GB/s；PCIe H2D 14.4 GB/s；GPU 功耗墙 100 W |
| 引擎 | Basalt 0.8.0 (`basalt.exe` + `serve.server`) |
| 模型 | `Qwen4-35B-A3B-abliterated-NVFP4.basalt`（MoE，专家流式） |
| 系统 | Windows 11，WDDM |
| 固定负载 | `--kv int8 --kv-resident 20480 --max-context 262144 --ple-io direct`，seed 1234 |

---

## 3. 优化原理：三层存储的容量再分配

MoE 每吐一个 token 都要路由 top-k 专家。命中显存专家槽就由 GPU 直接算；未命中则从页锁定内存或 SSD 拉权重，这段等待直接卡住 decode。

| 参数 | 旧 256K 档 | 新 12GB 档 | 作用 |
|---|---:|---:|---|
| `--vram-reserve-mib` | 700 | **300** | 少留显存给系统/驱动，腾出空间变成更多 GPU 专家槽 |
| `--resident-budget-gib` | 7 | **9** | 扩大页锁定 RAM 专家副本，按访问热度主动预读 |
| `--ram-reserve-mib` | 1024 | **512** | 收紧系统内存红线，给热专家副本让空间 |

结果是每 token 的专家来源从「SSD 冷读」变成「内存命中」：HTTP 稳态下 `hit = 91%`、`pcie = 0.0%`、`ssd < 1%`。

一句话公式：`吐字速度 ≈ dl ÷ (wait + pool + host + commit)`。上半截由投机解码管（本工程不动），下半截由内存分层管（本工程动的）。

---

## 4. 核心实测数据

### 4.1 主对照：ABBA 交错（A → B → B → A，同 seed，记录每步 RAM 与 GPU 状态）

| 步 | 臂 | SSD 冷专家 | conv | struct | prose | RAM 可用 / GPU |
|---:|---|---:|---:|---:|---:|---|
| 1 | A 旧 256K | 2257 / 3.7 GiB | 104 | 309 | 105 | 18.32 G / 57°C 36W |
| 2 | **B 新 12GB** | **812 / 1.3 GiB** | **129** | **340** | **125** | 18.39 G / 61°C 37W |
| 3 | **B 新 12GB** | **812 / 1.3 GiB** | **129** | **339** | **125** | 18.37 G / 61°C 39W |
| 4 | A 旧 256K | 2258 / 3.7 GiB | 103 | 309 | 109 | 18.34 G / 62°C 38W |

两次 A、两次 B 各自几乎完全一致，**conv +24.6%、struct +9.9%、prose +16.8%，SSD 冷专家 −64%**。三个任务难度不同：conv 接近日常聊天；struct 是 JSON 输出（草稿接受率 93%，最快）；prose 是散文（接受率约 50%，最吃力）。

### 4.2 CLI 同口径解码对照

同一模型文件 `Qwen4-35B-A3B-NVFP4.basalt`、同一份 prompt、同样生成 128 tokens：

| | 原来（旧日志） | 现在（新参数） |
|---|---:|---:|
| decode | **28.35 tok/s** (128 tok / 4514.5 ms) | **36.67 tok/s** (128 tok / 3490.3 ms) |
| CPU 专家 / 层 | 6.29 / 9.90 routed | 3.68 / 5.09 routed |
| SSD 冷专家 | 3.1 GiB | 2.2 GiB |
| 首 token 延迟 | 26.6 s | 13.4 s |

注：两次随机采样导致路由专家数略有差异，+29.4% 是实测提升但不算纯净 A/B；最干净的对照是 4.1 节。

### 4.3 HTTP 端到端（当前推荐配置，5 种真实请求形态）

| 请求 | 输入 token | 预填充 t/s | 输出 | **decode t/s** | acc / dl | TTFT | hit / pcie / ssd |
|---|---:|---:|---:|---:|---|---:|---|
| 短对话 | 55 | — | 300 | 94.8 | 41% / 2.2 | 0.4 s | 90.1% / 0.0% / 1.0% |
| 长输出 | 44 | — | 800 | **109.8** | 47% / 2.3 | 0.3 s | 91.1% / 0.0% / 0.9% |
| 中上下文 | 2428 | 1576 | 300 | 96.8 | 46% / 2.4 | 1.6 s | 91.6% / 0.0% / 0.8% |
| 长上下文 | 9606 | **1808** | 300 | **110.9** | 44% / 2.6 | 5.4 s | 91.8% / 0.0% / 0.7% |
| 短对话复测 | 55 | — | 300 | 105.7 | 42% / 2.3 | 0.3 s | 92.1% / 0.0% / 0.8% |

---

## 5. 数据词典：每个指标到底在量什么

| 字段 | 含义 | 怎么读 |
|---|---|---|
| `loading X GiB` | 启动时真正放进显存 + 页锁定 RAM 的权重 | 模型约 19.8 GiB，越接近越好 |
| `experts on SSD` | 装不下、生成时边算边读盘的专家数 | **最该盯的单一指标**，直接决定卡顿 |
| `expert cache N slots` | 显存常驻、GPU 能直接算的专家槽 | 越多越好，由显存减权重/KV/reserve 自动得出 |
| `RAM floor / copy target` | 系统内存红线 / 页锁定专家副本上限 | `ram-reserve` 别压到 0，否则拖死系统 |
| `accept %` | 投机解码草稿被大模型认可的比例 | 越高每轮吐字越多 |
| `dl` | 每个验证窗口平均吐几个字 = 1 + 平均接受草稿数 | 与 `accept` 一起决定分子 |
| `verify window: wait / pool / host / commit` | 每窗口耗时拆解：等 GPU / CPU 池算未命中专家 / 主机调度 / 提交结果 | 哪个大就优化哪个 |
| `hit / pcie / ssd` | 专家来源占比：显存命中 / 走 PCIe / 读盘 | 目标是 hit 高、pcie≈0、ssd≈0 |
| `ttft` | 首字延迟：问完多久开始出字 | 长上下文下由 prefill 主导 |

---

## 6. 关键发现与反例（比正结果更值钱）

1. **不交错测，结论会反过来。** 顺序跑 A→B 两遍，第一遍 B 快 +42%/+13%/+21%，第二遍 A 反而快（111 vs 70 tok/s）。原因是可用 RAM 从 15.4 涨到 18.4 GiB，加上 OS 页缓存预热和 GPU 温度漂移，`experts on SSD` 在 981～5351 之间乱跳。改用 ABBA 交错后结论才稳定。**判据：任何单次小于 ±10% 的差异只能判「未证明」。**
2. **投机解码是命门。** `--spec 0` 直接崩到 26/28/26 tok/s（默认 129/340/125 的 1/5～1/12），因为 `dl` 从 2.1–6.9 跌回 1。窗口也不是越大越好，`--spec 8` 是本机的甜点（4 和 12 都更慢）。
3. **KV streaming 是容量代价，不是加速。** 关掉 KV streaming 的 16K 档（`--kv-resident 0`）反而跑到 **139 / 349 / 130 tok/s**，全组最快；要 256K 窗口就得付这份钱。
4. **页锁定 RAM 优于 mmap。** `--mmap-experts` 的 SSD 冷读更少（1.8 GiB），但 prose 掉到 54 tok/s；页锁定副本会按热度主动预读，mmap 只能被缺页中断被动拉页。
5. **`--kv nvfp4` 与 int8 未证明差异**（72/260/56 vs 同段 int8），不推荐为这点收益冒精度风险。

完整 19 臂原始日志与逐项解读见 [`docs/实测数据全解.md`](docs/实测数据全解.md)。

---

## 7. 如何复跑

### 一键启动服务（推荐配置）

`deploy/启动35B-A3B-12GB.bat` 是本机实测版本。换机器时把以下 3 个路径改成自己的即可：

```bat
python -m serve.server ^
  --model "<你的模型路径>\Qwen4-35B-A3B-abliterated-NVFP4.basalt" ^
  --engine-bin "<你的 Basalt 目录>\bin\basalt.exe" ^
  --alias "Qwen4-35B-A3B" --port 8080 ^
  --kv int8 --kv-resident 20480 --max-context 262144 ^
  --vram-reserve-mib 300 --resident-budget-gib 9 --ram-reserve-mib 512 ^
  --ple-io direct
```

依赖：`jinja2`、`regex`、`pyyaml`、`tqdm`、`pypdf`（`serve.server` 需要）；`--engine-bin` 不可省略。

### 基准与交错复测

`scripts/` 下的脚本记录了完整的实验驱动逻辑（路径为作者本机路径，复跑前替换顶部的 `MODEL` / `BENCH` / `OUT_DIR`）：

```bash
python scripts/run_matrix.py       # 19 臂参数矩阵
python scripts/run_controlled.py   # 同内存条件受控复测
python scripts/run_abba.py         # A→B→B→A 交错对照（最关键）
python scripts/http_suite.py       # 5 组真实 HTTP 请求采样
```

---

## 8. 目录结构

```
.
├── README.md                          # 项目主页、结论、方法、数据词典
├── docs/实测数据全解.md                # 19 臂完整解读与硬件/内存账
├── scripts/
│   ├── run_matrix.py                  # 多臂矩阵驱动
│   ├── run_controlled.py              # 受控复测驱动
│   ├── run_abba.py                    # ABBA 交错驱动
│   ├── http_probe.py                  # 单次 HTTP 端到端探针
│   └── http_suite.py                  # 5 形态 HTTP 采样
├── data/
│   ├── abba/                          # ABBA 四步 JSON + 原始引擎日志
│   ├── arms/                          # 9 臂矩阵 JSON + 原始日志 + 硬件基线
│   ├── controlled/                    # 5 臂受控复测 JSON + 原始日志
│   └── http_suite_results.json        # HTTP 端到端原始结果
└── deploy/启动35B-A3B-12GB.bat        # 一键启动脚本
```

---

## 9. 方法来源与致谢

本工程的调参框架与测量纪律来自 [`1314521gjy/engine-tuning-kit`](https://github.com/1314521gjy/engine-tuning-kit)（Apache-2.0）中的 `host-memory-tiering`、`inference-tuning-playbook`，以及 [`1314521gjy/sss-ninfer-4080s`](https://github.com/1314521gjy/sss-ninfer-4080s) 的 `docs/GPU-TUNING.md`（Qwen4-35B-A3B 8–12 GB 档）。原作者做的是 NInfer/Strata 体系；本工程是把同一套方法论迁移到 **Basalt 0.8.0 + 12 GB 笔记本** 上的首次实测与验证。

---

## 10. 局限与风险备注

- 推荐档钉住约 **9.5 GiB 内存**，不能与后台其他 27B 模型同开；全部读数均在停掉后台模型、可用 RAM 18.3 GiB 下取得。
- `--vram-reserve-mib 300` 贴近 Windows 下限 256；若出现显存抖动，调回 500。
- 单臂读数波动极大（同参数 conv 可在 58–139 之间跳），**不要拿单次读数做决策**，务必交错测。
- 仍有约 1.3 GiB 冷专家在 SSD，首轮请求会偏慢；表中数字为热机稳态。
- 本仓库不含模型权重与引擎二进制，需自行准备 Basalt 0.8.0 与 `.basalt` 权重文件。
