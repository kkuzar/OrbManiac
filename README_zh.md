# OrbManiac

OrbManiac：用于地面站过境预测的 GPU/FPGA 加速 SGP4。English: [`README.md`](README.md).

OrbManiac 在固定的时间步长下，找出 X 颗 LEO 卫星在 Z 天内经过 Y 个地面站上空的全部过境。
一个数学源文件（`core/sgp4vis.h`）在 5 个后端上运行。所有后端读相同的输入文件，写相同的输出格式。
计划和规则：[`docs/impl/IMPLEMENTATION_PLAN.md`](docs/impl/IMPLEMENTATION_PLAN.md)、[`AGENTS.md`](AGENTS.md)。
复现全部测试：[`docs/REPRODUCE_TESTS_zh.md`](docs/REPRODUCE_TESTS_zh.md) 和根目录的 `Makefile`（`make help`）。

## 1. 架构

### 1.1 数据流

```mermaid
flowchart LR
  subgraph HOST["Mac: py/sv (Python, float64)"]
    F["fetch<br/>catalog.json (OMM)<br/>groundstations/*.json"] --> P["prep<br/>sgp4init, packing,<br/>bands, cell tables"]
    M["masks.json"] --> P
  end
  P -->|"job.bin sat.bin<br/>grp.bin tab.bin"| B
  subgraph B["Backends: compute only (core/sgp4vis.h, float32 + uint64)"]
    P2["P2 svcpu<br/>Rust + C++"]
    P3["P3 Metal<br/>MLX"]
    P4["P4 svcuda<br/>CUDA"]
    P5["P5 svfpga<br/>PYNQ + HLS"]
  end
  F --> R["P1 ref<br/>python-sgp4, float64<br/>(golden)"]
  B -->|pass.bin| C["cmp: agreement<br/>csv: passes.csv"]
  R -->|ref.npy| C
```

- `prep` 做全部解析、SGP4 初始化、时间转换和表的构建。后端只读 4 个契约文件，然后写 `pass.bin`。
- 标准答案（golden，P1）读星表，不读 `sat.bin`。所以 `prep` 里的打包错误会显示为不匹配。
- 如果每个方向上都有 99.99 % 的过境一致（±1 步），`cmp` 就接受这个输出。

### 1.2 每一步的数学（所有后端）

```mermaid
flowchart LR
  A["sv_pos<br/>SGP4 propagation<br/>(BAM angles, Kepler 5 x Newton)"] --> B["sv_itrs<br/>TEME to ITRS (GMST),<br/>cell index"]
  B --> C["sv_bits<br/>cell table: candidate stations;<br/>sv_test: elevation mask"]
  C --> D["sv_window<br/>bit edges: AOS / LOS,<br/>one record per pass"]
```

### 1.3 ZCU104 上的 FPGA（P5）

```mermaid
flowchart LR
  subgraph PS["Processing system (4 x Cortex-A53, PYNQ 4.0)"]
    H["svfpga.py<br/>splits the job into calls<br/>(1 band, <= 1024 sats, 1 day)"]
    D[("PS DDR4 2 GB<br/>CMA buffers")]
  end
  subgraph PL["Programmable logic (XCZU7EV)"]
    S["AXI SmartConnect"]
    subgraph L["sv_hls lane x N (N = 1, 2), DATAFLOW"]
      L1["pos<br/>II = 2"] --> L2["scan<br/>II = 1"] --> L3["bits<br/>II = 1"] --> L4["edge"] --> L5["store<br/>II = 1"]
    end
  end
  H -->|"HPM0: s_axilite<br/>registers"| S --> L
  L -->|"m_axi gmem0: job, sat, recs<br/>m_axi gmem1: grp, tab"| D
```

`m_axi` 端口通过 HP0 和 HP1 读写 PS DDR4。没有单独的 DMA IP。不使用 PL 的 DDR4 SODIMM。

### 1.4 标准答案测试（P1 和 P2）

```mermaid
flowchart LR
  CAT["catalog.json<br/>地面站、遮罩"] --> P1["P1 标准答案：py/sv/ref.py<br/>python-sgp4，float64，1 个核心"]
  CAT --> PREP["prep：job.bin sat.bin<br/>grp.bin tab.bin"] --> P2["P2 svcpu<br/>float32，所有核心"]
  SKY["Skyfield altaz<br/>（另一套几何代码）"] -.->|"pytest：过境边缘<br/>误差在 0.02 度以内"| P1
  P1 -->|"sv cmp：small、full100"| P2
  P2 -->|"sv cmp：d1、full、cosim"| X["P3、P4、P5、其他 CPU 上的 P2"]
  P1 -->|"sv cmp：small、full100"| X
```

- **P1 是标准答案**（`py/sv/ref.py`）。它和后端走不同的路径：
  - 它读取星表，不读取 `sat.bin`。
  - 它用 python-sgp4（float64）一次计算一颗卫星的所有时间步。
  - 卫星衰减以后的时间步，和 SGP4 出错的时间步，都被去掉。
  - 它用 Skyfield 的 GMST 把 TEME 转换为 ITRS。
  - 对每个地面站，它用该方位角的遮罩检查仰角。
  - 一次过境从第一个可见时间步（AOS）开始。过境时长是可见时间步的数量。
  - 它不用单元表，不用 float32，也不用时间窗口。所以 `prep` 或 `core/sgp4vis.h` 里的错误会显示为不一致。
- `pytest`（`test_golden`）再用 Skyfield 的 `altaz` 检查 P1：在随机选择的过境边缘，仰角穿过遮罩的位置误差在 0.02° 以内。
- P1 只用 1 个核心，速度慢（M4 Max 上 full100 用 571 s）。所以它只在 `small`（331 颗卫星，1 天）和 `full100`（170 颗卫星，15 天）上运行。
- **P2（`svcpu`）是大任务的参考答案。**
  - P2 在所有 CPU 核心上运行，用的是和 P3、P4、P5 相同的 `core/sgp4vis.h`。
  - 在 `small` 和 `full100` 上，P2 与 P1 的一致率是 99.9999 % 或更高。
  - 然后 P2 作为 `d1`、`full` 和 `cosim` 的参考答案。在这些任务上，P1 会用太长时间。
- **`sv cmp OUTPUT REFERENCE`**（`py/sv/post.py`）只有在以下条件全部满足时才输出 `'ok': True`：
  - 如果另一组里有同一颗卫星、同一个地面站的过境，而且 AOS 和 LOS 都相差不超过 ±1 步，这次过境就算匹配。
  - 两个方向上，都有 99.99 % 或更多的过境能匹配。
  - 两组的过境数量相差不超过 0.01 %。
  - 两组都没有重复的过境。
- 一致率不是 100 %，因为后端用 float32，P1 用 float64。在遮罩附近，一个很小的差别会让过境边缘移动 1 步。见第 4.4 节。

### 1.5 GPU 流水线（P3 和 P4）

P3（Metal，`py/sv/metal.py`）和 P4（CUDA，`cuda/svcuda.cu`）用相同的方案。每个 GPU 线程为 1 颗卫星和 1 个时间窗口运行 `core/sgp4vis.h` 的 `sv_window`。

```mermaid
flowchart TB
  A["主机：读取 job.bin sat.bin grp.bin tab.bin<br/>复制到 GPU 内存，只复制 1 次"] --> B["对每个地面站组 g（128 个地面站）<br/>对每个 86,400 步（1 天）的启动块"]
  B --> C["启动 kernel：n_sat x 24 个线程<br/>线程 t：卫星 s = t mod n_sat<br/>窗口 k0 = 块起点 + (t div n_sat) x 3,600 步"]
  C --> D["每个线程：sv_window(s, g, k0, k0 + 3,600)<br/>AOS 在窗口内的每次过境写一条记录"]
  D --> E["记录：计数器 atomicAdd，<br/>然后写入输出缓冲区"]
  E --> F{"数量 > 缓冲区？"}
  F -->|是| G["加大缓冲区，<br/>重新运行这个块"] --> C
  F -->|否| H["把记录复制回主机，<br/>把块头和记录写入 pass.bin"] --> B
```

- 相邻线程处理相邻的卫星。`prep` 按高度带给卫星排序，所以一个 warp 读取相同的单元表。
- 一个线程负责在它的窗口内开始的过境。如果过境还没有结束，线程会越过窗口终点继续跟踪，最多 `tail` 步（最长可能的过境），然后写出记录。
- 一个启动块是 1 天。这样每个 kernel 都短于 Windows 的 2 s 显示超时（TDR）。
- P3 每个 threadgroup 有 64 个线程。P4 每个 block 有 128 个线程。

**P4 vanilla 和 P4 sync。** 这 2 个程序来自同一个 `svcuda.cu`。`cuda/build.bat` 把它编译 2 次。`svcuda_sync.exe` 加了 `-DSV_SYNCWARP`，所以 `sv_window` 每一步开头的 `SV_WARP_SYNC()` 变成 `__syncwarp()`。在 vanilla 版本里，`SV_WARP_SYNC()` 是空的。

```mermaid
flowchart LR
  S0["k = k0"] --> W["SV_WARP_SYNC()<br/>vanilla：什么都不做<br/>sync：__syncwarp()"]
  W --> Q{"k >= 窗口终点<br/>而且没有未结束的过境？"}
  Q -->|是| END["线程结束"]
  Q -->|否| BITS["sv_bits(k)：SGP4、ITRS、单元表、<br/>候选地面站的遮罩检查"]
  BITS --> EDGE["和第 k - 1 步比较边缘：<br/>上升 = AOS，下降 = 写记录"]
  EDGE --> INC["k = k + 1"] --> W
```

- 一个 warp 有 32 个线程（lane）。只有当这些 lane 在代码的同一个位置时，它们才能一起执行 1 条指令。
- 每个 lane 在一步里的工作量不同。候选地面站的数量取决于单元，有些卫星会因为 SGP4 出错而停止。另外，有未结束过境的 lane 会越过窗口终点继续运行，其他 lane 则停止。
- **Vanilla：** lane 分开以后不再汇合，所以它们会走到不同的时间步。`ncu` 在 `d1` 上显示：每条指令只有 32 个 lane 里的 4.1 个在工作。
- **Sync：** `__syncwarp()` 让 warp 的所有 lane 在每一步开头汇合。它们只在一步之内分开，然后再次汇合。
- **结果：** sync 在 `full` 上快 1.27 倍，在 `d1` 上快 1.50 倍，在 `full100` 上快 3.01 倍（不写盘）。两个程序都通过 `sv cmp`，过境数量相同（第 4.2 节）。
- P3 没有 sync 版本。它已经是最快的后端（第 4.1 节）。

## 2. 目标平台

| # | 芯片 | 架构 | 在上面运行的后端 |
|---|---|---|---|
| 1 | Apple M4 Max CPU，14 个核心 | ARM64 | P1 Python，P2 Rust + C++ |
| 2 | Apple M4 Max GPU，32 个核心 | Apple GPU (Metal) | P3 |
| 3 | AMD Ryzen 7 3700X，8 核 / 16 线程 | AMD64 | P1 Python，P2 Rust + C++ (MSVC) |
| 4 | NVIDIA RTX 3080 Ti | Ampere GPU (sm_86) | P4 vanilla，P4 sync |
| 5 | Xilinx XCZU7EV 处理系统，4 x Cortex-A53，1.2 GHz | ARM64 | P1 Python，P2 Rust + C++ (gcc) |
| 6 | Xilinx XCZU7EV 可编程逻辑 | FPGA | P5，N 个通道 |

未测试：XCZU7EV 的 Mali-400 MP2 GPU。它只支持 OpenGL ES 2.0 图形。它没有计算 API（没有 OpenCL、CUDA 和 Vulkan compute）。

## 3. 任务

星表：CelesTrak `active` OMM，2026-12-06T19:19Z，16,930 条记录。任务开始时间 2026-12-07T00:00Z，步长 1 s，117 个地面站，5° 遮罩（`small`：2 个测试遮罩）。

| 任务 | 卫星 | 天数 | 步数 | 参照 | 过境 |
|---|---|---|---|---|---|
| small | 331 | 1 | 86,400 | P1 标准答案 | 189,108 |
| d1 | 16,135（全部 LEO） | 1 | 86,400 | P2 | 9,122,351 (73.0 MB) |
| cosim | 34 | 0.004 | 346 | P2 | 177 |
| full | 16,135 | 15 | 1,296,000 | P2 | 135,485,995 (1.08 GB) |
| full100 | 170（1 % 样本） | 15 | 1,296,000 | P1 标准答案 | 1,455,591 |

## 4. 结果

所有数字都是实测值，文中写“理论值”的除外。时间是 3 次运行的中位数，单位是秒。文件：`runs/bench_*.txt`（[`docs/REPRODUCE_TESTS_zh.md`](docs/REPRODUCE_TESTS_zh.md) 的第 5 节）。CSV 副本：[`results/`](results/)（第 4.6 节）。1 sat-step = 1 颗卫星在 1 个时间步。完整任务有 16,135 x 1,296,000 = 20.9 x 10^9 sat-steps。

### 4.1 时间和速度

| 目标 | 后端 | d1 | full | full，不写盘 | 速度，full（10^9 sat-steps/s） | 运行时功率 | 能耗，full |
|---|---|---|---|---|---|---|---|
| M4 Max GPU | P3 Metal | 0.76 | 10.06 | - | 2.08 | 未测量 | - |
| RTX 3080 Ti | P4 sync | 0.83 | 12.51 | 11.38 | 1.84 | 314 W（只有 GPU） | 3.6 kJ |
| RTX 3080 Ti | P4 vanilla | 1.20 | 15.45 | 14.49 | 1.44 | 314 W（只有 GPU） | 4.6 kJ |
| XCZU7EV PL，2 个通道，250 MHz | P5 | 8.7 (16.7) | 137.9 (146.3) | 126.5 | 0.165（理论值：0.25） | 22.1 W（整块板子） | 2.8 kJ |
| XCZU7EV PL，1 个通道，250 MHz | P5 | 17.1 (25.0) | 271.4 (279.6) | 252.9 | 0.083（理论值：0.125） | 16.0 W（整块板子；空闲 12.2 W） | 4.0 kJ |
| M4 Max CPU，14 个核心 | P2 | 14.60 | 219.45 | - | 0.095 | 未测量 | - |
| Ryzen 7 3700X，16 线程 | P2 (MSVC) | 65.57 | 989.15 | - | 0.021 | 未测量 | - |
| XCZU7EV PS，4 x A53 | P2 (gcc) | 633.2 | 9,508（1 次运行） | - | 0.0022 | 未测量 | - |

full100 上的 P1（Python 标准答案，float64，1 个核心）：M4 Max 571.1 s，Ryzen 7 3700X 2,358.5 s，4 x A53 14,236.4 s（3.95 小时）。

- “full，不写盘”：P4 写到 `NUL`，P5 写到 `/dev/null`。
- P5：第一个数字是 `svfpga.py` 里的时间。括号里的数字是整个命令的时间。它还包含 Python 的启动和比特流的加载（约 8 s）。
- 能耗 = 不写盘的时间（没有这个时间时，用完整时间）x 运行时功率。GPU 的数字不包含电脑的其余部分。板子的数字是整块板子（12 V 输入）。
- A53 的 full 时间来自板子上的文件时间（开始 02:00:30.7，结束 04:38:59.0）。那次运行的 SSH 连接中断了，所以 `time` 那一行丢失了。

### 4.2 一致率

当每个方向上都有 99.99 % 的过境一致（±1 步）时，`sv cmp` 接受输出。下面每个输出都打印 `'ok': True`。

| 任务 | 参照（过境） | 输出 | 过境 | 一致率（输出在参照里 / 参照在输出里） |
|---|---|---|---|---|
| small | P1 标准答案 (189,108) | P5 FPGA（1 个和 2 个通道），P2 A53 | 189,108 | 100 % / 100 % |
| | | P2 Mac，P2 Ryzen，P3 Metal，P4 vanilla，P4 sync | 189,109 | 99.99947 % / 100 % |
| full100 | P1 标准答案 (1,455,591) | P2 Mac，P3，P4 vanilla，P4 sync | 1,455,591 | 99.99993 % / 99.99993 % |
| | | P5 FPGA（1 个和 2 个通道） | 1,455,590 | 100 % / 99.99993 % |
| | | P1 Ryzen，P1 A53 | 1,455,591 | 完全相同（逐位相同） |
| d1 | P2 Mac (9,122,351) | P4 vanilla，P4 sync | 9,122,353 | 99.99998 % / 100 % |
| | | P3 Metal | 9,122,352 | 99.99998 % / 99.99999 % |
| | | P2 Ryzen | 9,122,356 | 99.99993 % / 99.99999 % |
| | | P2 A53 | 9,122,350 | 100 % / 99.99999 % |
| | | P5 FPGA（1 个和 2 个通道） | 9,122,346 | 100 % / 99.99995 % |
| full | P2 Mac (135,485,995) | P3 Metal | 135,486,002 | 99.99997 % / 99.99998 % |
| | | P4 vanilla，P4 sync | 135,486,010 | 99.99998 % / 99.99999 % |
| | | P2 Ryzen | 135,485,995 | 99.99998 % / 99.99998 % |
| | | P2 A53 | 135,485,987 | 99.999996 % / 99.99999 % |
| | | P5 FPGA（1 个和 2 个通道） | 135,485,874 | 99.999998 % / 99.99991 % |
| | P5 FPGA，1 个通道 | P5 FPGA，2 个通道 | 135,485,874 | 100 % / 100 %（过境相同，记录顺序不同） |
| cosim | P2 Mac (177) | HLS C 仿真 | 177 | 100 % / 100 % |
| | HLS C 仿真 | HLS RTL 协同仿真 | 177 | 100 % / 100 %（逐位相同） |

Mac 上的 `pytest`（`make test`）：16 个通过。它也在 Mac CPU 上运行 CUDA 的主机代码和内核代码，以及 PYNQ 主机程序（带 HLS C 代码）。
`make cmp` 运行了 34 次比较：全部打印 `'ok': True`。日志：`runs/cmp_all.log`。

### 4.3 FPGA 构建（250 MHz，Vivado 2023.2）

| 项目 | HLS 估计，1 个通道（`sv_hls_csynth.rpt`） | 布局布线之后，1 个通道（`utilization.rpt`，`timing.rpt`） | 布局布线之后，2 个通道 |
|---|---|---|---|
| LUT | 149,541 (64 %) | 82,484 (35.8 %) | 168,013 (72.9 %) |
| FF | 313,906 (68 %) | 100,224 (21.8 %) | 205,756 (44.7 %) |
| BRAM | 159 (25 %) | 58.5 (18.8 %) | 117 (37.5 %) |
| URAM | 16 (16 %) | 16 (16.7 %) | 32 (33.3 %) |
| DSP | 500 (28 %) | 501 (29.0 %) | 1,002 (58.0 %) |
| 时钟 | 估计 3.239 ns | 4.000 ns 已满足，WNS +0.088 ns，WHS +0.010 ns，0 个失败端点 | 4.000 ns 已满足，WNS +0.033 ns，WHS +0.009 ns，0 个失败端点 |

电脑上的构建时间：HLS C 综合 85 分钟（1 个核心），RTL 协同仿真 99 分钟，Vivado 1 个通道 69 分钟，2 个通道 2 小时（8 个线程）。

### 4.4 原因

| 结果 | 原因 |
|---|---|
| P4 sync 比 P4 vanilla 快 1.27 到 3.0 倍（full 14.49 到 11.38 s，d1 1.13 到 0.75 s，full100 2.07 到 0.69 s） | d1 上的 ncu：在 vanilla 里，每条指令只有一个 warp 的 32 个线程中的 4.1 个是活动的。这些线程的循环长度不同，所以它们走到不同的步。每一步开头的 `__syncwarp()` 让这些线程保持在同一步。 |
| 在 full 上，M4 Max GPU（10.06 s，含写文件）比 RTX 3080 Ti（11.38 s，不写文件）更快 | 没有详细测量。Mac 的 CPU 和 GPU 用同一块内存，所以 1.08 GB 的输出不经过 PCIe。 |
| 写盘在电脑上用 1.1 s（full：写文件 12.51 s，写 `NUL` 11.38 s），在板子上用 18.5 s（271.4 到 252.9 s） | 输出有 1.08 GB。电脑写到 NVMe 盘。板子通过 A53 写到 USB 3 SSD。 |
| Ryzen 7 3700X 比 M4 Max CPU 慢 4.5 倍（P2），在 P1 上慢 4.1 倍。4 个 A53 核心慢 43 倍（P2）和 25 倍（P1）。 | 全部 16 个线程都是 100 %（已检查）。P1 用 1 个核心，没有编译器的差别，它显示几乎相同的比值。所以大部分差别来自每个核心的速度，不是 MSVC。 |
| 1 个 FPGA 通道达到理论速度的 66 %（full 252.9 s，理论值 167 s）。2 个通道快 2.0 倍（126.5 s），也是 66 %。 | 理论值：循环 `pos` 的 II = 2，所以 250 MHz / 2 = 125 x 10^6 sat-steps/s。损失：A53 主机程序（Python，约 1 个核心，94 %）为每个 band、每 1,024 颗卫星、每一天各启动一次调用，并读取记录。每次调用还要加载表（0.71 ms）。 |
| 1 个 FPGA 通道比同一块芯片上的 4 个 A53 核心快 38 倍（252.9 s 和 9,508 s）。2 个通道快 75 倍。 | PL 通道在深流水线里每 2 个周期运行一个 sat-step。A53 运行相同的 C++，每个核心约 0.55 x 10^6 sat-steps/s。 |
| 对于完整任务，2 个 FPGA 通道比 GPU 用的能量少（2.8 kJ 和 3.6 kJ）。1 个通道用 4.0 kJ。 | 板子用 16 W（1 个通道）或 22 W（2 个通道）。GPU 用 314 W，但比 2 个通道快 11 倍。第二个通道增加 6 W，并把时间减半。GPU 的数字不包含电脑。 |
| HLS 估计 1 个通道的 LUT 64 %、FF 68 %，但真实用量是 35.8 % 和 21.8 % | HLS 看不到 Vivado 的逻辑优化。用 1 个通道构建的 `utilization.rpt` 来选 N。按 HLS 的数字，N 是 1。按真实的数字，N 是 2，2 个通道放得下（72.9 % LUT）并且满足时序。 |
| 250 MHz 满足时序，但裕量很小（1 个通道 WNS +0.088 ns，2 个通道 +0.033 ns） | HLS 估计是 3.239 ns。1 个通道最慢的布线路径是 3.912 ns。这比 300 MHz 的周期（3.333 ns）长，所以 300 MHz 需要修改设计。 |
| 所有输出的一致率都是 99.9999 % 或更高，不是 100 % | 后端用 float32。标准答案用 float64。在仰角遮罩附近，很小的差别会让过境边缘移动 1 步，或者增加或删除很短的过境。每个编译器（clang、MSVC、gcc、nvcc、HLS）对 float32 数学的舍入略有不同。 |
| P1 在 M4 Max（ARM64）、Ryzen（AMD64）和 Cortex-A53（ARM64）上给出逐位相同的结果 | `python-sgp4` 在 C 里用 float64，没有 fast-math。3 个都用 IEEE 754 双精度。 |
| 34 颗卫星 x 346 步的 RTL 协同仿真用了 99 分钟 | 仿真器在每个时钟周期计算 310,000 个触发器的每个信号。1 s 的硬件时间约等于 100 天的仿真。 |
| Vivado 第一次没有给通道分配地址（`BD 41-1356`，`BD 41-2909`） | SSH 用户的 Windows 区域用逗号做小数点。这时 Vivado 2023.2 的 IP 脚本会失败。`Set-Culture en-US` 解决了这个问题（教程第 1.2 节）。 |
| XCZU7EV 的 Mali-400 GPU 没有测试 | 它只支持 OpenGL ES 2.0。它没有计算 API。 |

### 4.5 加速倍数（快多少倍）

速度 = sat-steps / 时间。P2 到 P5 的速度来自 full 任务（20.9 x 10^9 sat-steps）；如果测了不写盘的时间，就用不写盘的时间。P1 只在 full100（220 x 10^6 sat-steps）上运行，所以它的速度来自这个任务。"x" = 这一行的速度 / 这一列目标的速度。

| 目标 | 速度（10^6 sat-steps/s） | x P1 标准答案，M4 Max | x P2，4 x A53 | x P2，Ryzen |
|---|---|---|---|---|
| M4 Max GPU，P3 | 2,079 | 5,388x | 945x | 98.3x |
| RTX 3080 Ti，P4 sync | 1,838 | 4,764x | 836x | 86.9x |
| RTX 3080 Ti，P4 vanilla | 1,443 | 3,741x | 656x | 68.3x |
| PL，2 个通道，P5 | 165 | 428x | 75.2x | 7.82x |
| M4 Max CPU，P2 | 95.3 | 247x | 43.3x | 4.51x |
| PL，1 个通道，P5 | 82.7 | 214x | 37.6x | 3.91x |
| Ryzen 7 3700X，P2 | 21.1 | 54.8x | 9.61x | 1x |
| 4 x A53，P2 | 2.20 | 5.70x | 1x | 0.104x |
| M4 Max，P1 标准答案（1 个核心） | 0.386 | 1x | 0.175x | 0.0182x |
| Ryzen 7 3700X，P1 标准答案（1 个核心） | 0.0934 | 0.242x | 0.0425x | 0.00442x |
| 4 x A53，P1 标准答案（1 个核心） | 0.0155 | 0.0401x | 0.00704x | 0.000732x |

范围是 1x 到 5,388x。所以第一个图用对数坐标轴：0 = 1x，1 = 10x，2 = 100x，3 = 1,000x。其他图用线性坐标轴。每个标签都写出它的数值。

```mermaid
xychart-beta horizontal
  title "比 M4 Max 上的 P1 标准答案快多少倍（对数轴：1 = 10x，2 = 100x，3 = 1,000x）"
  x-axis ["M4 GPU P3：5,388x", "3080 Ti sync：4,764x", "3080 Ti vanilla：3,741x", "PL 2 通道：428x", "M4 CPU P2：247x", "PL 1 通道：214x", "Ryzen P2：54.8x", "A53 P2：5.70x", "P1 标准答案 M4：1x"]
  y-axis "log10(x)" 0 --> 4
  bar [3.73, 3.68, 3.57, 2.63, 2.39, 2.33, 1.74, 0.76, 0]
```

```mermaid
xychart-beta horizontal
  title "加速器与同一台机器的 CPU（P2）相比（x）"
  x-axis ["3080 Ti sync 比 Ryzen：86.9x", "PL 2 通道 比 A53：75.2x", "3080 Ti vanilla 比 Ryzen：68.3x", "PL 1 通道 比 A53：37.6x", "M4 GPU 比 M4 CPU：21.8x"]
  y-axis "x" 0 --> 100
  bar [86.9, 75.2, 68.3, 37.6, 21.8]
```

```mermaid
xychart-beta horizontal
  title "同一硬件上的一个改动（x）"
  x-axis ["sync 比 vanilla，full100：3.01x", "2 通道 比 1 通道，full：2.00x", "sync 比 vanilla，d1：1.50x", "sync 比 vanilla，full：1.27x", "不写盘，3080 Ti sync：1.10x", "不写盘，PL 2 通道：1.09x", "不写盘，PL 1 通道：1.07x"]
  y-axis "x" 0 --> 3.5
  bar [3.01, 2.00, 1.50, 1.27, 1.10, 1.09, 1.07]
```

```mermaid
xychart-beta
  title "同一个 CPU 上，P2（float32，所有核心）比 P1 标准答案（float64，1 个核心）（x）"
  x-axis ["M4 Max：247x", "Ryzen 3700X：226x", "4 x A53：142x"]
  y-axis "x" 0 --> 300
  bar [247, 226, 142]
```

```mermaid
xychart-beta
  title "P1 标准答案（float64，1 个核心）：比 A53 快多少倍（x）"
  x-axis ["M4 Max：24.9x", "Ryzen 3700X：6.04x", "4 x A53：1x"]
  y-axis "x" 0 --> 30
  bar [24.9, 6.04, 1]
```

```mermaid
xychart-beta
  title "full 任务的能耗：比 3080 Ti vanilla 少多少倍（x）"
  x-axis ["PL 2 通道，2.8 kJ：1.63x", "3080 Ti sync，3.6 kJ：1.27x", "PL 1 通道，4.0 kJ：1.12x", "3080 Ti vanilla，4.6 kJ：1x"]
  y-axis "x" 0 --> 2
  bar [1.63, 1.27, 1.12, 1]
```

```mermaid
xychart-beta
  title "FPGA 速度与通道数（10^6 sat-steps/s）：理论值（上）和实测值（66 %）"
  x-axis "通道数" ["1", "2"]
  y-axis "10^6 sat-steps/s" 0 --> 260
  line [125, 250]
  line [83, 165]
```

```mermaid
xychart-beta
  title "布线后的 FPGA 资源（%）：2 个通道（上）和 1 个通道"
  x-axis ["LUT", "FF", "BRAM", "URAM", "DSP"]
  y-axis "占 XCZU7EV 的 %" 0 --> 100
  line [72.9, 44.7, 37.5, 33.3, 58.0]
  line [35.8, 21.8, 18.8, 16.7, 29.0]
```

### 4.6 原始数据

文件夹 [`results/`](results/) 里有 CSV 格式的测量数据。它们来自 [`docs/REPRODUCE_TESTS_zh.md`](docs/REPRODUCE_TESTS_zh.md) 第 5 节的 `runs/` 文件。上面所有的表和图都来自这些文件。

| 文件 | 每一行 | 列 |
|---|---|---|
| [`times.csv`](results/times.csv) | 1 次计时运行 | platform, device, backend, job, output（`file`，或 `null` = 不写盘）, run, seconds, command_seconds（P5：整个命令）, source |
| [`agreement.csv`](results/agreement.csv) | 1 个 `sv cmp` 结果（34 个）和 2 个 P1 相同性检查 | job, output_file, output, reference, passes_output, passes_reference, pct_output_in_reference, pct_reference_in_output, ok |
| [`power_gpu.csv`](results/power_gpu.csv) | `make win-cuda` 时的 1 个 `nvidia-smi` 采样（0.2 s） | t_s, power_w, gpu_util_pct |
| [`power_zcu104.csv`](results/power_zcu104.csv) | `make zcu-run` 时的 1 个板子采样（0.5 s，INA226，12 V 输入） | lanes, t_s, power_w |
| [`fpga_resources.csv`](results/fpga_resources.csv) | 1 个资源或时序项目 | item, hls_estimate_1_lane, routed_1_lane, routed_2_lanes, available |

## 5. 运行（Mac，在 `py/` 里）

```sh
uv sync --extra metal --extra dev
uv run python -m sv fetch                                   # data/catalog.json + data/groundstations/
echo '{}' > ../data/masks.json                              # no mask data: 5 deg for all stations
uv run python -m sv prep --cat ../data/catalog.json --masks ../data/masks.json --start 2026-12-07T00:00:00 --days 1 --out ../runs/d1
(cd ../rust && cargo build --release) && ../rust/target/release/svcpu ../runs/d1 ../runs/d1/pass.bin   # P2
uv run python -m sv metal ../runs/d1                        # P3, writes pass_metal.bin
uv run python -m sv cmp ../runs/d1/pass_metal.bin ../runs/d1/pass.bin
uv run python -m sv csv ../runs/d1                          # passes.csv
SV_CAT=../data/catalog.json uv run pytest -q
```

所有平台，从仓库根目录运行：`cp local.mk.example local.mk`，设置值，然后运行 `make help`。目标的顺序在 [`docs/REPRODUCE_TESTS_zh.md`](docs/REPRODUCE_TESTS_zh.md) 里。机器的设置：[`docs/TUTORIAL_WIN10_ZCU104_zh.md`](docs/TUTORIAL_WIN10_ZCU104_zh.md)。
