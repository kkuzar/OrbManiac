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

All numbers are measured, except where the text says "theory". Time is the median of 3 runs, in seconds. Files: `runs/bench_*.txt` (section 5 of [`docs/REPRODUCE_TESTS.md`](docs/REPRODUCE_TESTS.md)). 1 sat-step = 1 satellite at 1 time step. The full job has 16,135 x 1,296,000 = 20.9 x 10^9 sat-steps.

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

### 4.5 Charts

The numbers come from sections 4.1 and 4.3. The axes are linear.

```mermaid
xychart-beta horizontal
  title "Speed, full job (10^6 sat-steps/s, higher is better)"
  x-axis ["M4 GPU P3", "3080 Ti sync", "3080 Ti vanilla", "PL 2 lanes", "M4 CPU P2", "PL 1 lane", "Ryzen P2", "A53 P2"]
  y-axis "10^6 sat-steps/s" 0 --> 2200
  bar [2080, 1840, 1440, 165, 95, 83, 21, 2.2]
```

The A53 bar (2.2) is too short to see.

```mermaid
xychart-beta
  title "Energy, full job (kJ, lower is better)"
  x-axis ["PL 2 lanes", "3080 Ti sync", "PL 1 lane", "3080 Ti vanilla"]
  y-axis "kJ" 0 --> 5
  bar [2.8, 3.6, 4.0, 4.6]
```

```mermaid
xychart-beta
  title "FPGA speed by lanes (10^6 sat-steps/s): theory (top) and measured"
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

```mermaid
xychart-beta
  title "P1 golden on full100, 1 core (s, lower is better)"
  x-axis ["M4 Max", "Ryzen 3700X", "4 x A53"]
  y-axis "s" 0 --> 15000
  bar [571.1, 2358.5, 14236.4]
```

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
