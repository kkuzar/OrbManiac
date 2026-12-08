# OrbManiac

OrbManiac: GPU/FPGA-accelerated SGP4 for ground station pass prediction. 中文: [`README_zh.md`](README_zh.md).

OrbManiac finds all passes of X LEO satellites over Y ground stations during Z days, at a fixed time step.
One math source (`core/sgp4vis.h`) runs on 5 backends. All backends read the same input files and write the same output format.
Plan and rules: [`docs/impl/IMPLEMENTATION_PLAN.md`](docs/impl/IMPLEMENTATION_PLAN.md), [`AGENTS.md`](AGENTS.md).
Reproduce all tests: [`docs/REPRODUCE_TESTS.md`](docs/REPRODUCE_TESTS.md) and the root `Makefile` (`make help`).

## 1. Architecture

### 1.1 Data flow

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

- `prep` does all parsing, SGP4 initialization, time conversion, and table builds. A backend only reads the 4 contract files and writes `pass.bin`.
- The golden reference (P1) reads the catalog, not `sat.bin`. Thus a packing error in `prep` shows as a mismatch.
- `cmp` accepts an output if 99.99 % of the passes agree in each direction (±1 step).

### 1.2 Per step math (all backends)

```mermaid
flowchart LR
  A["sv_pos<br/>SGP4 propagation<br/>(BAM angles, Kepler 5 x Newton)"] --> B["sv_itrs<br/>TEME to ITRS (GMST),<br/>cell index"]
  B --> C["sv_bits<br/>cell table: candidate stations;<br/>sv_test: elevation mask"]
  C --> D["sv_window<br/>bit edges: AOS / LOS,<br/>one record per pass"]
```

### 1.3 FPGA (P5) on the ZCU104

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

The `m_axi` ports read and write the PS DDR4 through HP0 and HP1. There is no separate DMA IP. The PL DDR4 SODIMM is not used.

### 1.4 Golden test (P1 and P2)

```mermaid
flowchart LR
  CAT["catalog.json<br/>stations, masks"] --> P1["P1 golden: py/sv/ref.py<br/>python-sgp4, float64, 1 core"]
  CAT --> PREP["prep: job.bin sat.bin<br/>grp.bin tab.bin"] --> P2["P2 svcpu<br/>float32, all cores"]
  SKY["Skyfield altaz<br/>(other geometry code)"] -.->|"pytest: pass edges<br/>within 0.02 deg"| P1
  P1 -->|"sv cmp on small, full100"| P2
  P2 -->|"sv cmp on d1, full, cosim"| X["P3, P4, P5, P2 on other CPUs"]
  P1 -->|"sv cmp on small, full100"| X
```

- **P1 is the golden reference** (`py/sv/ref.py`). It has a separate path from the backends:
  - It reads the catalog, not `sat.bin`.
  - It uses python-sgp4 (float64) for all steps of one satellite at a time.
  - It drops the steps after decay or with an SGP4 error.
  - It turns TEME into ITRS with the GMST of Skyfield.
  - For each station, it tests the elevation against the mask of that azimuth.
  - A pass starts at the first visible step (AOS). Its duration is the count of visible steps.
  - It uses no cell tables, no float32, and no time windows. Thus an error in `prep` or in `core/sgp4vis.h` shows as a mismatch.
- `pytest` (`test_golden`) checks P1 again with Skyfield `altaz`: at a random set of pass edges, the elevation crosses the mask within 0.02°.
- P1 uses 1 core and is slow (571 s for full100 on the M4 Max). Thus it runs only on `small` (331 satellites, 1 day) and `full100` (170 satellites, 15 days).
- **P2 (`svcpu`) is the reference for the large jobs.**
  - P2 runs the same `core/sgp4vis.h` as P3, P4, and P5, on all CPU cores.
  - On `small` and `full100`, P2 agrees with P1 on 99.9999 % or more of passes.
  - Then P2 is the reference for `d1`, `full`, and `cosim`, where P1 would take too long.
- **`sv cmp OUTPUT REFERENCE`** (`py/sv/post.py`) prints `'ok': True` only if all of these are true:
  - A pass has a match if the other set has a pass of the same satellite and station, and the AOS and LOS are both within ±1 step.
  - 99.99 % or more of the passes have a match, in each direction.
  - The two pass counts are within 0.01 %.
  - Neither set has a duplicate pass.
- The match is not 100 % because the backends use float32 and P1 uses float64. Near the mask, a small difference moves a pass edge by 1 step. See section 4.4.

### 1.5 GPU pipeline (P3 and P4)

P3 (Metal, `py/sv/metal.py`) and P4 (CUDA, `cuda/svcuda.cu`) use the same plan. Each GPU thread runs `sv_window` of `core/sgp4vis.h` for 1 satellite and 1 time window.

```mermaid
flowchart TB
  A["Host: read job.bin sat.bin grp.bin tab.bin<br/>copy them to GPU memory 1 time"] --> B["for each station group g (128 stations)<br/>for each launch block of 86,400 steps (1 day)"]
  B --> C["kernel launch: n_sat x 24 threads<br/>thread t: satellite s = t mod n_sat<br/>window k0 = block start + (t div n_sat) x 3,600 steps"]
  C --> D["each thread: sv_window(s, g, k0, k0 + 3,600)<br/>one record for each pass with AOS in its window"]
  D --> E["record: atomicAdd on a counter,<br/>then write to the output buffer"]
  E --> F{"count > buffer?"}
  F -->|yes| G["make the buffer larger,<br/>run the block again"] --> C
  F -->|no| H["copy the records to the host,<br/>write block header + records to pass.bin"] --> B
```

- Neighbor threads have neighbor satellites. `prep` sorts the satellites by altitude band, so a warp reads the same cell tables.
- A thread owns the passes that start in its window. It follows an open pass past the window end, up to `tail` steps (the longest possible pass), and then writes it.
- A launch block is 1 day. This keeps each kernel shorter than the 2 s Windows display time-out (TDR).
- P3 uses 64 threads for each threadgroup. P4 uses 128 threads for each block.

**P4 vanilla and P4 sync.** The 2 programs come from the same `svcuda.cu`. `cuda/build.bat` compiles it 2 times. `svcuda_sync.exe` has `-DSV_SYNCWARP`, so `SV_WARP_SYNC()` at the start of each step of `sv_window` becomes `__syncwarp()`. In the vanilla build, `SV_WARP_SYNC()` is empty.

```mermaid
flowchart LR
  S0["k = k0"] --> W["SV_WARP_SYNC()<br/>vanilla: nothing<br/>sync: __syncwarp()"]
  W --> Q{"k >= window end<br/>and no open pass?"}
  Q -->|yes| END["thread ends"]
  Q -->|no| BITS["sv_bits(k): SGP4, ITRS, cell table,<br/>mask test of the candidate stations"]
  BITS --> EDGE["edges against step k - 1:<br/>rise = AOS, fall = record"]
  EDGE --> INC["k = k + 1"] --> W
```

- A warp has 32 threads (lanes). The lanes run 1 instruction together only when they are at the same point in the code.
- The work of one step is different for each lane. The number of candidate stations depends on the cell, and some satellites stop on an SGP4 error. Also, a lane with an open pass runs past the window end, and the other lanes stop.
- **Vanilla:** the lanes do not join again after they split, so they move to different steps. `ncu` on `d1` shows only 4.1 of 32 lanes active for each instruction.
- **Sync:** `__syncwarp()` makes all lanes of the warp meet at the start of each step. They split only inside one step, and then they join again.
- **Result:** sync is 1.27 times faster on `full`, 1.50 times on `d1`, and 3.01 times on `full100` (with no disk write). Both programs pass `sv cmp` with the same pass counts (section 4.2).
- P3 has no sync variant. It is already the fastest backend (section 4.1).

## 2. Targets

| # | Chip | Architecture | Backends on it |
|---|---|---|---|
| 1 | Apple M4 Max CPU, 14 cores | ARM64 | P1 Python, P2 Rust + C++ |
| 2 | Apple M4 Max GPU, 32 cores | Apple GPU (Metal) | P3 |
| 3 | AMD Ryzen 7 3700X, 8 cores / 16 threads | AMD64 | P1 Python, P2 Rust + C++ (MSVC) |
| 4 | NVIDIA RTX 3080 Ti | Ampere GPU (sm_86) | P4 vanilla, P4 sync |
| 5 | Xilinx XCZU7EV processing system, 4 x Cortex-A53 at 1.2 GHz | ARM64 | P1 Python, P2 Rust + C++ (gcc) |
| 6 | Xilinx XCZU7EV programmable logic | FPGA | P5, N lanes |

Not tested: the Mali-400 MP2 GPU of the XCZU7EV. It supports only OpenGL ES 2.0 graphics. It has no compute API (no OpenCL, no CUDA, no Vulkan compute).

## 3. Jobs

Catalog: CelesTrak `active` OMM, 2026-12-06T19:19Z, 16,930 records. Job start 2026-12-07T00:00Z, 1 s step, 117 stations, 5° masks (`small`: 2 test masks).

| Job | Satellites | Days | Steps | Reference | Passes |
|---|---|---|---|---|---|
| small | 331 | 1 | 86,400 | P1 golden | 189,108 |
| d1 | 16,135 (all LEO) | 1 | 86,400 | P2 | 9,122,351 (73.0 MB) |
| cosim | 34 | 0.004 | 346 | P2 | 177 |
| full | 16,135 | 15 | 1,296,000 | P2 | 135,485,995 (1.08 GB) |
| full100 | 170 (1 % sample) | 15 | 1,296,000 | P1 golden | 1,455,591 |

## 4. Results

All numbers are measured, except where the text says "theory". Time is the median of 3 runs, in seconds. Files: `runs/bench_*.txt` (section 5 of [`docs/REPRODUCE_TESTS.md`](docs/REPRODUCE_TESTS.md)). CSV copies: [`results/`](results/) (section 4.6). 1 sat-step = 1 satellite at 1 time step. The full job has 16,135 x 1,296,000 = 20.9 x 10^9 sat-steps.

### 4.1 Time and speed

| Target | Backend | d1 | full | full, no disk write | Speed, full (10^9 sat-steps/s) | Power while busy | Energy, full |
|---|---|---|---|---|---|---|---|
| M4 Max GPU | P3 Metal | 0.76 | 10.06 | - | 2.08 | not measured | - |
| RTX 3080 Ti | P4 sync | 0.83 | 12.51 | 11.38 | 1.84 | 314 W (GPU only) | 3.6 kJ |
| RTX 3080 Ti | P4 vanilla | 1.20 | 15.45 | 14.49 | 1.44 | 314 W (GPU only) | 4.6 kJ |
| XCZU7EV PL, 2 lanes, 250 MHz | P5 | 8.7 (16.7) | 137.9 (146.3) | 126.5 | 0.165 (theory: 0.25) | 22.1 W (whole board) | 2.8 kJ |
| XCZU7EV PL, 1 lane, 250 MHz | P5 | 17.1 (25.0) | 271.4 (279.6) | 252.9 | 0.083 (theory: 0.125) | 16.0 W (whole board; idle 12.2 W) | 4.0 kJ |
| M4 Max CPU, 14 cores | P2 | 14.60 | 219.45 | - | 0.095 | not measured | - |
| Ryzen 7 3700X, 16 threads | P2 (MSVC) | 65.57 | 989.15 | - | 0.021 | not measured | - |
| XCZU7EV PS, 4 x A53 | P2 (gcc) | 633.2 | 9,508 (1 run) | - | 0.0022 | not measured | - |

P1 (Python golden, float64, 1 core) on full100: M4 Max 571.1 s, Ryzen 7 3700X 2,358.5 s, 4 x A53 14,236.4 s (3.95 hours).

- "full, no disk write": P4 writes to `NUL`, P5 to `/dev/null`.
- P5: the first number is the time in `svfpga.py`. The number in parentheses is the whole command. It also has the Python start and the bitstream load (about 8 s).
- Energy = time with no disk write (else the full time) x power while busy. The GPU number does not include the rest of the PC. The board number is the whole board (12 V input).
- The A53 full time comes from the file times on the board (start 02:00:30.7, end 04:38:59.0). The SSH link of that run stopped, so the `time` line is lost.

### 4.2 Agreement

`sv cmp` accepts an output when 99.99 % of the passes agree in each direction (±1 step). Every output below prints `'ok': True`.

| Job | Reference (passes) | Output | Passes | Agreement (output in ref / ref in output) |
|---|---|---|---|---|
| small | P1 golden (189,108) | P5 FPGA (1 and 2 lanes), P2 A53 | 189,108 | 100 % / 100 % |
| | | P2 Mac, P2 Ryzen, P3 Metal, P4 vanilla, P4 sync | 189,109 | 99.99947 % / 100 % |
| full100 | P1 golden (1,455,591) | P2 Mac, P3, P4 vanilla, P4 sync | 1,455,591 | 99.99993 % / 99.99993 % |
| | | P5 FPGA (1 and 2 lanes) | 1,455,590 | 100 % / 99.99993 % |
| | | P1 Ryzen, P1 A53 | 1,455,591 | identical (bit for bit) |
| d1 | P2 Mac (9,122,351) | P4 vanilla, P4 sync | 9,122,353 | 99.99998 % / 100 % |
| | | P3 Metal | 9,122,352 | 99.99998 % / 99.99999 % |
| | | P2 Ryzen | 9,122,356 | 99.99993 % / 99.99999 % |
| | | P2 A53 | 9,122,350 | 100 % / 99.99999 % |
| | | P5 FPGA (1 and 2 lanes) | 9,122,346 | 100 % / 99.99995 % |
| full | P2 Mac (135,485,995) | P3 Metal | 135,486,002 | 99.99997 % / 99.99998 % |
| | | P4 vanilla, P4 sync | 135,486,010 | 99.99998 % / 99.99999 % |
| | | P2 Ryzen | 135,485,995 | 99.99998 % / 99.99998 % |
| | | P2 A53 | 135,485,987 | 99.999996 % / 99.99999 % |
| | | P5 FPGA (1 and 2 lanes) | 135,485,874 | 99.999998 % / 99.99991 % |
| | P5 FPGA, 1 lane | P5 FPGA, 2 lanes | 135,485,874 | 100 % / 100 % (same passes, other record order) |
| cosim | P2 Mac (177) | HLS C simulation | 177 | 100 % / 100 % |
| | HLS C simulation | HLS RTL co-simulation | 177 | 100 % / 100 % (bit for bit) |

`pytest` on the Mac (`make test`): 16 passed. It also runs the CUDA host and kernel code and the PYNQ host with the HLS C code on the Mac CPU.
`make cmp` ran 34 comparisons: all print `'ok': True`. Log: `runs/cmp_all.log`.

### 4.3 FPGA build (250 MHz, Vivado 2023.2)

| Item | HLS estimate, 1 lane (`sv_hls_csynth.rpt`) | After place and route, 1 lane (`utilization.rpt`, `timing.rpt`) | After place and route, 2 lanes |
|---|---|---|---|
| LUT | 149,541 (64 %) | 82,484 (35.8 %) | 168,013 (72.9 %) |
| FF | 313,906 (68 %) | 100,224 (21.8 %) | 205,756 (44.7 %) |
| BRAM | 159 (25 %) | 58.5 (18.8 %) | 117 (37.5 %) |
| URAM | 16 (16 %) | 16 (16.7 %) | 32 (33.3 %) |
| DSP | 500 (28 %) | 501 (29.0 %) | 1,002 (58.0 %) |
| Clock | 3.239 ns estimate | 4.000 ns met, WNS +0.088 ns, WHS +0.010 ns, 0 failing endpoints | 4.000 ns met, WNS +0.033 ns, WHS +0.009 ns, 0 failing endpoints |

Build times on the PC: HLS C synthesis 85 min (1 core), RTL co-simulation 99 min, Vivado 69 min for 1 lane and 2 hours for 2 lanes (8 threads).

### 4.4 Reasons

| Result | Reason |
|---|---|
| P4 sync is 1.27 to 3.0 times faster than P4 vanilla (full 14.49 to 11.38 s, d1 1.13 to 0.75 s, full100 2.07 to 0.69 s) | ncu on d1: in vanilla, only 4.1 of 32 lanes of a warp are active for each instruction. The lanes have different loop lengths, so they move to different steps. `__syncwarp()` at the start of each step keeps the lanes together. |
| M4 Max GPU (10.06 s, with the file) is faster than the RTX 3080 Ti (11.38 s, with no file) on full | Not measured in detail. The Mac has one memory for the CPU and the GPU, so the 1.08 GB output does not go through PCIe. |
| The disk write costs 1.1 s on the PC (full: 12.51 s to a file, 11.38 s to `NUL`) and 18.5 s on the board (271.4 to 252.9 s) | 1.08 GB of output. The PC writes to an NVMe disk. The board writes to a USB 3 SSD through the A53. |
| The Ryzen 7 3700X is 4.5 times slower than the M4 Max CPU (P2) and 4.1 times slower on P1. The 4 A53 cores are 43 times slower (P2) and 25 times slower (P1). | All 16 threads were at 100 % (checked). P1 uses 1 core and has no compiler difference, and it shows almost the same ratio. Thus most of the difference is the speed of each core, not MSVC. |
| 1 FPGA lane reaches 66 % of its theoretical speed (full 252.9 s, theory 167 s). 2 lanes are 2.0 times faster (126.5 s), also at 66 %. | Theory: loop `pos` has II = 2, so 250 MHz / 2 = 125 x 10^6 sat-steps/s. Loss: the A53 host (Python, about 1 core at 94 %) starts one call for each band, each 1,024 satellites, and each day, and reads the records. Each call also loads the tables (0.71 ms). |
| 1 FPGA lane is 38 times faster than the 4 A53 cores of the same chip (252.9 s and 9,508 s). 2 lanes are 75 times faster. | The PL lane runs one sat-step every 2 cycles in a deep pipeline. The A53 runs the same C++ at about 0.55 x 10^6 sat-steps/s for each core. |
| 2 FPGA lanes use less energy than the GPU for the full job (2.8 kJ and 3.6 kJ). 1 lane uses 4.0 kJ. | The board uses 16 W (1 lane) or 22 W (2 lanes). The GPU uses 314 W but is 11 times faster than 2 lanes. A second lane adds 6 W and halves the time. The GPU number does not include the PC. |
| HLS estimates 64 % LUT and 68 % FF for 1 lane, but the real use is 35.8 % and 21.8 % | HLS does not see the logic optimization of Vivado. Use `utilization.rpt` of a 1-lane build to choose N. With the HLS numbers, N is 1. With the real numbers, N is 2, and 2 lanes fit (72.9 % LUT) and meet timing. |
| 250 MHz is met, but with a small margin (WNS +0.088 ns for 1 lane, +0.033 ns for 2 lanes) | The HLS estimate is 3.239 ns. The slowest routed path of 1 lane is 3.912 ns. This is more than the period of 300 MHz (3.333 ns), so 300 MHz needs design changes. |
| All outputs agree to 99.9999 % or better, not to 100 % | The backends use float32. The golden reference uses float64. Near the elevation mask, a small difference moves a pass edge by 1 step, or adds or removes a very short pass. Each compiler (clang, MSVC, gcc, nvcc, HLS) rounds the float32 math a little differently. |
| P1 gives bit-identical results on the M4 Max (ARM64), the Ryzen (AMD64), and the Cortex-A53 (ARM64) | `python-sgp4` uses float64 in C with no fast-math. All 3 use IEEE 754 double precision. |
| The RTL co-simulation took 99 min for 34 satellites x 346 steps | The simulator calculates each signal of 310,000 flip-flops at each clock cycle. 1 s of hardware time is about 100 days of simulation. |
| Vivado did not give addresses to the lane (`BD 41-1356`, `BD 41-2909`) on the first try | The Windows region of the SSH user had a comma as the decimal sign. The IP scripts of Vivado 2023.2 then fail. `Set-Culture en-US` fixed it (tutorial section 1.2). |
| The Mali-400 GPU of the XCZU7EV is not tested | It supports only OpenGL ES 2.0. It has no compute API. |

### 4.5 Speed-up (how many times faster)

Speed = sat-steps / time. The full job (20.9 x 10^9 sat-steps) gives the speed of P2 to P5, with no disk write if it was measured. P1 runs only on full100 (220 x 10^6 sat-steps), so its speed comes from that job. "x" = speed of the row / speed of the column target.

| Target | Speed (10^6 sat-steps/s) | x P1 golden, M4 Max | x P2, 4 x A53 | x P2, Ryzen |
|---|---|---|---|---|
| M4 Max GPU, P3 | 2,079 | 5,388x | 945x | 98.3x |
| RTX 3080 Ti, P4 sync | 1,838 | 4,764x | 836x | 86.9x |
| RTX 3080 Ti, P4 vanilla | 1,443 | 3,741x | 656x | 68.3x |
| PL, 2 lanes, P5 | 165 | 428x | 75.2x | 7.82x |
| M4 Max CPU, P2 | 95.3 | 247x | 43.3x | 4.51x |
| PL, 1 lane, P5 | 82.7 | 214x | 37.6x | 3.91x |
| Ryzen 7 3700X, P2 | 21.1 | 54.8x | 9.61x | 1x |
| 4 x A53, P2 | 2.20 | 5.70x | 1x | 0.104x |
| M4 Max, P1 golden (1 core) | 0.386 | 1x | 0.175x | 0.0182x |
| Ryzen 7 3700X, P1 golden (1 core) | 0.0934 | 0.242x | 0.0425x | 0.00442x |
| 4 x A53, P1 golden (1 core) | 0.0155 | 0.0401x | 0.00704x | 0.000732x |

The range is 1x to 5,388x. Thus the first chart uses a log axis: 0 = 1x, 1 = 10x, 2 = 100x, 3 = 1,000x. The other charts use a linear axis. Each label shows its value.

```mermaid
xychart-beta horizontal
  title "Times faster than the P1 golden on the M4 Max (log axis: 1 = 10x, 2 = 100x, 3 = 1,000x)"
  x-axis ["M4 GPU P3: 5,388x", "3080 Ti sync: 4,764x", "3080 Ti vanilla: 3,741x", "PL 2 lanes: 428x", "M4 CPU P2: 247x", "PL 1 lane: 214x", "Ryzen P2: 54.8x", "A53 P2: 5.70x", "P1 golden M4: 1x"]
  y-axis "log10(x)" 0 --> 4
  bar [3.73, 3.68, 3.57, 2.63, 2.39, 2.33, 1.74, 0.76, 0]
```

```mermaid
xychart-beta horizontal
  title "Accelerator vs the CPU (P2) of the same machine (x)"
  x-axis ["3080 Ti sync vs Ryzen: 86.9x", "PL 2 lanes vs A53: 75.2x", "3080 Ti vanilla vs Ryzen: 68.3x", "PL 1 lane vs A53: 37.6x", "M4 GPU vs M4 CPU: 21.8x"]
  y-axis "x" 0 --> 100
  bar [86.9, 75.2, 68.3, 37.6, 21.8]
```

```mermaid
xychart-beta horizontal
  title "One change on the same hardware (x)"
  x-axis ["sync vs vanilla, full100: 3.01x", "2 lanes vs 1 lane, full: 2.00x", "sync vs vanilla, d1: 1.50x", "sync vs vanilla, full: 1.27x", "no disk write, 3080 Ti sync: 1.10x", "no disk write, PL 2 lanes: 1.09x", "no disk write, PL 1 lane: 1.07x"]
  y-axis "x" 0 --> 3.5
  bar [3.01, 2.00, 1.50, 1.27, 1.10, 1.09, 1.07]
```

```mermaid
xychart-beta
  title "P2 (float32, all cores) vs P1 golden (float64, 1 core), same CPU (x)"
  x-axis ["M4 Max: 247x", "Ryzen 3700X: 226x", "4 x A53: 142x"]
  y-axis "x" 0 --> 300
  bar [247, 226, 142]
```

```mermaid
xychart-beta
  title "P1 golden (float64, 1 core): times faster than the A53 (x)"
  x-axis ["M4 Max: 24.9x", "Ryzen 3700X: 6.04x", "4 x A53: 1x"]
  y-axis "x" 0 --> 30
  bar [24.9, 6.04, 1]
```

```mermaid
xychart-beta
  title "Energy for the full job: times less than the 3080 Ti vanilla (x)"
  x-axis ["PL 2 lanes, 2.8 kJ: 1.63x", "3080 Ti sync, 3.6 kJ: 1.27x", "PL 1 lane, 4.0 kJ: 1.12x", "3080 Ti vanilla, 4.6 kJ: 1x"]
  y-axis "x" 0 --> 2
  bar [1.63, 1.27, 1.12, 1]
```

```mermaid
xychart-beta
  title "FPGA speed by lanes (10^6 sat-steps/s): theory (top) and measured (66 %)"
  x-axis "Lanes" ["1", "2"]
  y-axis "10^6 sat-steps/s" 0 --> 260
  line [125, 250]
  line [83, 165]
```

```mermaid
xychart-beta
  title "FPGA resources after route (%): 2 lanes (top) and 1 lane"
  x-axis ["LUT", "FF", "BRAM", "URAM", "DSP"]
  y-axis "% of XCZU7EV" 0 --> 100
  line [72.9, 44.7, 37.5, 33.3, 58.0]
  line [35.8, 21.8, 18.8, 16.7, 29.0]
```

### 4.6 Raw data

The folder [`results/`](results/) has the measured data as CSV files. They come from the `runs/` files of section 5 of [`docs/REPRODUCE_TESTS.md`](docs/REPRODUCE_TESTS.md). All tables and charts above come from these files.

| File | Rows | Columns |
|---|---|---|
| [`times.csv`](results/times.csv) | 1 timed run | platform, device, backend, job, output (`file` or `null` = no disk write), run, seconds, command_seconds (P5: the whole command), source |
| [`agreement.csv`](results/agreement.csv) | 1 `sv cmp` result (34) and 2 P1 identity checks | job, output_file, output, reference, passes_output, passes_reference, pct_output_in_reference, pct_reference_in_output, ok |
| [`power_gpu.csv`](results/power_gpu.csv) | 1 `nvidia-smi` sample (0.2 s) during `make win-cuda` | t_s, power_w, gpu_util_pct |
| [`power_zcu104.csv`](results/power_zcu104.csv) | 1 board sample (0.5 s, INA226, 12 V input) during `make zcu-run` | lanes, t_s, power_w |
| [`fpga_resources.csv`](results/fpga_resources.csv) | 1 resource or timing item | item, hls_estimate_1_lane, routed_1_lane, routed_2_lanes, available |

## 5. Run (Mac, in `py/`)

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

All platforms, from the repository root: `cp local.mk.example local.mk`, set the values, then `make help`. The order of the targets is in [`docs/REPRODUCE_TESTS.md`](docs/REPRODUCE_TESTS.md). Machine setup: [`docs/TUTORIAL_WIN10_ZCU104.md`](docs/TUTORIAL_WIN10_ZCU104.md).
