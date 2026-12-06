# SGP4 Pass Finder: Implementation Plan for 5 Platforms

| Item | Value |
|---|---|
| Document | `impl/IMPLEMENTATION_PLAN.md` |
| Parent | [`../REPORT.md`](../REPORT.md) (research report). Section 15 lists the changes from the report. |
| Date | 2026-12-05 |
| Revision | 3 (after review round 2) |
| Writing standard | ASD-STE100 structure rules (unofficial, not certified). Technical names stay as they are. |
| Status | Ready for agentic coding. See section 0.2 for the verification status of each part. |
| Target repo | A new, separate repository. This plan does not create it. |

---

## 0. Summary

### 0.1 What the tool does

The tool finds all passes of X LEO satellites over Y ground stations during Z days.

- X, Y, and Z are inputs. Nothing is hard coded.
- The **full job** of this plan is X ≈ 29,000, Y = 117, Z = 15, with a 1 s step.
- X depends on the catalog that you can download (section 10).
  - CelesTrak gives the `active` group without an account. On 2026-12-05 it had 16,927 records in OMM JSON format, and 16,132 of them are LEO.
  - The 3LE form of the same group had 15,800 records (15,021 LEO). The TLE format cannot hold the catalog numbers above 99,999.
  - Space-Track gives about 29,000 LEO objects (debris included) with an account.
- Each station has an azimuth mask: a minimum elevation for each 1° of azimuth. If a station has no mask data, the tool uses 5° for all 360 azimuth bins.
- The time step is an input. The default step is 1 s. The tool does not refine the times between steps.
- The output is one record for each pass: satellite, station, AOS step (first visible step), and duration (the number of visible steps).

The tool runs on 5 platforms:

| # | Platform | Language | Machine | Role |
|---|---|---|---|---|
| P1 | CPU reference | Python (numpy, python-sgp4 float64) | Mac | Golden data. Slow. |
| P2 | CPU fast | Rust host + shared C++ core | Mac | Baseline. |
| P3 | GPU Apple | Python + MLX + Metal | Mac (M4 Max GPU) | Fast path on the Mac. |
| P4 | GPU NVIDIA | CUDA C++ | Win10 PC (RTX 3080 Ti) | Fast path on the PC. |
| P5 | FPGA | Vitis HLS C++ + PYNQ host | ZCU104 | Hardware acceleration. |

### 0.2 Verification status of this plan

All results in this section come from runs on the Mac (Apple M4 Max, 14 CPU cores = 10P + 4E, 32 GPU cores) on 2026-12-05.

- The main test catalog is a CelesTrak `active` download in 3LE format (15,800 records, 15,021 LEO). The job start is 2026-12-06T00:00:00 UTC, if the table does not give a different start.
- A second catalog is a CelesTrak `active` download in OMM JSON format (16,927 records, 16,132 LEO, 1,127 catalog numbers above 99,999). The table rows that used it say "OMM".

| Part | Status | Result |
|---|---|---|
| `core/sgp4vis.h` (float32 SGP4) | Compiled and run (clang, Metal) | Position error against python-sgp4 float64, 15 days, 3.9 million samples of 15,021 satellites: median 1.3 m, p99 6.3 m, p99.9 34 m, maximum 129 m. With elements that are 10 days older: maximum 169 m. |
| P1 Python golden reference | Run | 295 satellites × 117 stations × 2 days in 146 s (1 process). |
| P2 Rust CPU | Built and run | 1-day job (15,021 LEO × 117 stations, 1 s step): 13.8 s. OMM: 16,132 LEO in 15.2 s. |
| P3 Metal (MLX) | Run | Same 1-day job: 0.7 s. Against the P2 output: 8,470,845 and 8,470,842 passes, 99.99995 % and 99.99999 % agreement. OMM: 0.76 s, 9,122,423 and 9,122,420 passes, same agreement. |
| P4 CUDA | Written, **not compiled** (no NVIDIA GPU on the Mac). Syntax check with clang and a mock CUDA header: 0 errors. | Same core header and same contract as P3. |
| P5 HLS kernel | **C simulation on the Mac only** (mock `hls_stream.h`, with and without `-D__SYNTHESIS__`) | Agrees with P2 for 100 % of the passes (±1 step, both directions) on all 4 jobs below. The two builds write the same bytes. On the co-simulation job, the small job, and the 1-day job (8,470,842 passes), the pass set is exactly the P2 pass set. Not synthesized. |
| P5 Vitis HLS Tcl, Vivado Tcl, PYNQ host | Written, **not run** | Needs Vivado 2024.1 on Win10 and the board. |
| `fetch.py` | Run one time for CelesTrak and for the station files. The Space-Track path is **not run** (no account). | 16,927 OMM records, `catalog.txt`, 8 station files (117 stations). A second run in less than 2 hours stops with a message. |
| OMM path: `fetch` → `prep` → backends | Run | Small job of section 7.1 from the OMM catalog (331 satellites, 188,562 golden passes): P2, P3, and the two P5 C simulation builds agree with golden for 100 % of the passes. |
| More than 2 station groups | Run | 432 stations (117 + 315 SatNOGS stations with flat masks from 0° to 60°), 4 groups, 52 satellites, 0.25 day, 4 launch blocks: P2, P3, and the P5 C simulation agree with golden for 100 % of 23,672 passes. |
| Clean-room check | Run | A tree that has only the listings of section 6 ran the Mac commands of sections 7.1 to 7.8 (M0 to M4, M6) with `uv` and `cargo`, with the OMM catalog and Python 3.12.12 (`py/.python-version`). All `cmp` commands printed `'ok': True`. pytest printed `8 passed, 2 skipped` in M3 and `10 passed` in M4. `uv sync` wrote `py/uv.lock`, and `cargo build` wrote `rust/Cargo.lock`. |
| pytest suite (`py/tests`) | Run | `10 passed` in 33 s with the 3LE catalog, and `10 passed` in 39 s with the OMM catalog. Without MLX (simulated): `8 passed, 2 skipped`. |

Agreement with the golden reference (P1) within ±1 step. "→" is the share of the backend passes that the golden set contains. "←" is the share of the golden passes that the backend output contains.

| Job | Golden passes | P2 Rust | P3 Metal | P5 C simulation (2 builds) |
|---|---|---|---|---|
| A: 295 satellites, 117 stations, 2 days, 39 custom masks | 735,545 | 735,546 passes. → 99.9985 %, ← 99.9986 % | 735,550 passes. → 99.9977 %, ← 99.9984 % | 735,546 passes. → 99.9985 %, ← 99.9986 %. Against P2: 100 % |
| B: 53 satellites, 234 stations (2 groups: each station 2 times), 1.25 days (2 launch blocks), start 06:30 UTC, 78 custom masks | 164,590 | 164,584 passes. → 99.9976 %, ← 99.9939 % | 164,586 passes. → 99.9988 %, ← 99.9964 % | 164,584 passes. → 99.9976 %, ← 99.9939 %. Against P2: 100 % |
| C: 158 satellites + 3 synthetic eccentric objects (e = 0.19 to 0.22, 11.26 to 11.6 rev/day, mean perigee height 176 km to 406 km), 3 days | 265,861 | 265,861 passes. → 100 %, ← 100 % | 265,861 passes. → 100 %, ← 100 % | 265,861 passes. → 100 %, ← 100 % |
| D: the 20 satellites with the most negative BSTAR + the 10 with the highest BSTAR, 15 days | 279,857 | 279,857 passes. → 100 %, ← 100 % | 279,857 passes. → 100 %, ← 100 % | 279,857 passes. → 100 %, ← 100 % |

Other checks (section 8 gives the procedures):

| Check | Result |
|---|---|
| Radius bounds of `prep` against the float64 radius each 30 s, all 15,021 LEO | 15 days: 0 samples out of the bounds. The smallest margin at the upper bound is 19.3 km. 30 days: 0 samples out of the bounds. 424 satellites decay or have an SGP4 error in 30 days. Their lower bound is the Earth radius. |
| Cell tables against float64 visibility (no backend), 15-day job | All 15,021 satellites, each 13th step, the 2 test masks of section 7.1: 4.70 × 10^9 visible samples. 0 visible samples have no bit. 0 samples with a sure bit are not visible. |
| `tail` against the longest pass | Jobs A to D: the longest golden pass is 1,418, 1,423, 2,956, and 1,054 steps. `tail` is 1,559, 1,554, 3,929, and 1,344 steps. In job C, the longest passes of the 3 eccentric objects are 2,742, 2,635, and 2,956 steps. 1-day job at 0° masks: 10,436,294 P2 passes, the longest is 2,220 steps, `tail` is 2,613. No satellite has a pass that is longer than its own bound (largest ratio 0.95). |
| Golden reference against Skyfield `altaz` (independent geometry code) | `test_golden`: 300 pass edges (150 at a jagged mask), no contradiction of more than 0.02°. A larger sample (2,946 golden passes of the small job at flat masks, 11,784 edge samples): 0 contradictions. A direct comparison of the golden geometry with Skyfield (51 satellites, 117 stations, 1 day, 3.0 million samples with an elevation from 0° to 80°): the largest difference is 0.00002° in elevation and 0.0001° in azimuth. |
| Compare and decode speed | 2 × 8.47 million passes: 2.0 s, 0.7 GB of memory |

### 0.3 Performance for the full job

Full job: 29,018 LEO × 117 stations × 15 days × 1 s step = 3.76 × 10^10 satellite-steps. The output is about 245 million passes, 1.96 GB.

| Platform | Time | Source |
|---|---|---|
| P1 Python golden (1 process) | ≈ 30 h | Measured rate × job size |
| P2 Rust CPU, M4 Max 14 cores | ≈ 6.7 min | Measured 1-day rate × 29 |
| P3 Metal, M4 Max 32-core GPU | ≈ 19 s | Measured 1-day rate × 29 |
| P4 CUDA, RTX 3080 Ti | ≈ 6–16 s | **Estimate**. Measure in M5. |
| P5 ZCU104, 2 or 3 kernel lanes at ≈ 187.5 MHz or 250 MHz | ≈ 140–285 s compute | **Estimate** from a cycle model (2.82 cycles for each satellite-step). Measure in M8. |
| P5 output to storage or network | + 20 s to 200 s | **Estimate**. See section 11.2. |

The FPGA does not win on speed against a modern GPU. Its value is energy per job (board power is about 20 W, an estimate) and the learning value. Section 11 gives the details.

---

## 1. Goal, scope, and limits

### 1.1 Goal

Make a set of small programs that compute the same pass list on 5 platforms from the same binary input files. All 5 outputs must agree with the float64 golden reference within ±1 time step.

### 1.2 In scope

1. Download of the satellite catalog (OMM JSON) and the station list (GeoJSON).
2. Station masks: a JSON file with 360 values for each station, or the default 5°.
3. Host preparation in Python: SGP4 initialization, record packing, cell tables, altitude bands.
4. Five compute backends with one input contract and one output contract.
5. Decode of the output to CSV, and compare of two pass sets.
6. Tests and benchmarks.

### 1.3 Out of scope (YAGNI)

If a measurement or a user request shows the need for an item in this table, add the item. If not, do not add it.

| Item | Reason |
|---|---|
| TCA, maximum elevation, range | The user asked for pass times only. P1 can compute them later for a single pass. |
| Sub-step time refinement | The user selected a fixed 1 s step. |
| Deep-space SGP4 (SDP4) | LEO only. The host rejects deep-space records. |
| Atmospheric refraction | Not requested. The mask can include a margin. |
| Polar motion, UT1 change during the job | The effect is less than 15 m. See section 3.8. |
| Velocity output | Not needed for visibility. |
| GUI, web service, database | Not requested. |
| FP64 GPU path | Metal has no FP64, and FP64 is slow on consumer GPUs. float32 + 64-bit integer angles are sufficient (section 0.2). |
| Multi-board FPGA cluster | Measure one board first. |

### 1.4 Limits of the contract

`prep` and the backends stop with an error message if a job is not in these limits.

| Limit | Value | Cause |
|---|---|---|
| Satellites per job | < 1,048,575 | 20-bit field. The value 2^20 − 1 is reserved for the FPGA end token. |
| Stations per job | ≤ 16,384 | 14-bit field. |
| Stations per group | 128 | One bit for each station in 4 × 32-bit words. `prep` puts more stations into more groups. |
| Steps per launch block | ≤ 131,072 | 17-bit AOS offset. The backends use 86,400. |
| Steps per job | < 2^30 | 30-bit AOS field in the sort key of `post.py`. At a 1 s step, this is 34 years. |
| Pass duration | ≤ 8,191 steps | 13-bit field. `prep` computes `tail`, an upper bound on the pass length in steps (section 3.7.6). It stops if `tail` > 8,191. |
| Step | ≥ about 0.6 s for all orbits in the LEO filter | The longest possible pass (e = 0.25, 11.25 rev/day) is about 72 min. For the active catalog of 2026-12-05, `tail` is 2,613 steps at 1 s. |
| Orbit | Mean motion > 11.25 rev/day, e < 0.25, near-earth SGP4 | Host filter (the LEO filter). |

---

## 2. Terms

| Term | Meaning in this document |
|---|---|
| Step | One time sample. Step k is at `t0 + k × dt`. |
| Pass | A maximal run of visible steps for one (satellite, station) pair. |
| AOS step | The first visible step of a pass. |
| LOS step | The first step after the pass that is not visible. LOS step = AOS step + duration. |
| Duration | The number of visible steps in a pass. |
| Mask | The minimum elevation for each 1° azimuth bin of a station (360 values). Bin i covers azimuth [i°, i+1°). |
| BAM | Binary angle: a 64-bit unsigned integer where 2^64 = 2π. A wrap at 2π is free. |
| Group | Up to 128 stations. Each station has one bit in a 128-bit visibility set. |
| Band | An altitude band: a set of satellites with similar radius bounds. Each band has its own cell tables. |
| Cell | One 2° × 2° box of the sub-satellite point: 90 latitude bins × 180 longitude bins. |
| Sure bit | The station is visible from every point of the cell for every radius of the band. No test is necessary. |
| Maybe bit | The station can be visible. The exact mask test is necessary. |
| Launch block | A range of steps that one backend call covers (86,400 steps by default). |
| Window | A part of a launch block that one GPU thread covers (3,600 steps). |
| Tail | An upper bound on the pass length in steps. A thread can use this number of steps after its window end to complete a pass. |
| Lane | One instance of the HLS kernel in the FPGA. |
| Golden | The float64 reference output from P1. |
| Contract | The binary input files and the binary output file that all backends share. |
| Full job | 29,018 LEO × 117 stations × 15 days × 1 s (section 0.3). |
| Small job, 1-day job, co-simulation job | The test jobs of section 7.1. |

---

## 3. Architecture

### 3.1 Data flow

```text
            Mac (Python)                                   any backend (compute only)
 ┌──────────────────────────────────┐                ┌──────────────────────────────┐
 │ fetch  → catalog.json (OMM)      │                │ P2 svcpu   (Rust + C++ core) │
 │        → groundstations/*.json   │   job.bin      │ P3 metal   (MLX + core)      │
 │ masks.json (optional)            │   sat.bin      │ P4 svcuda  (CUDA + core)     │
 │ prep   → SGP4 init, pack, bands, ├───grp.bin─────►│ P5 svfpga  (PYNQ + HLS core) │
 │          cell tables             │   tab.bin      │                              │
 │          meta.json (names, ids)  │                └──────────────┬───────────────┘
 └──────────────────────────────────┘                    pass.bin   │
 ┌──────────────────────────────────┐                               │
 │ csv    → passes.csv              │◄──────────────────────────────┘
 │ cmp    → agreement with golden   │◄── ref (P1, float64, from the catalog, not from sat.bin)
 └──────────────────────────────────┘
```

### 3.2 Responsibility split

1. The host (`py/sv/prep.py`) does all parsing, all SGP4 initialization (`sgp4init`), all geometry setup, and all table builds. It uses float64.
2. A backend only reads the 4 contract files and writes `pass.bin`. It does no parsing, no initialization, and no time conversion.
3. The golden reference (`py/sv/ref.py`) reads the catalog, not `sat.bin`. Thus a packing error in `prep.py` shows as a mismatch in the tests.
4. `ref.py` uses these functions of `prep.py`: `load_sats`, `load_stations`, `load_masks`, `station`, `alive`. `test_golden` checks this shared geometry against Skyfield `altaz`.
5. `meta.json` holds the names and the ids. No backend reads it.

### 3.3 One math source

`core/sgp4vis.h` is the only file with SGP4 and visibility math. Four compilers use the same file. The table also shows MSVC, which is not tested.

| Compiler | Macro path | Notes |
|---|---|---|
| clang / gcc (P2, P5 C simulation) | plain C++ | `sinf`, `cosf`, `sqrtf`, `atan2f`, `rintf` from `<cmath>` |
| Metal (P3) | `__METAL_VERSION__` | `device` and `thread` address spaces. Five macros map the float function names to the Metal names. |
| nvcc (P4) | `__CUDACC__` | `__device__`, `sincosf`, `__ffs`. The float function names prevent a promotion to double. |
| Vitis HLS (P5) | plain C++ + `__SYNTHESIS__` | The HLS math library supplies the `<cmath>` functions. No compiler builtins. |
| MSVC (P2 on Win10) | plain C++ + `_MSC_VER` | **Not compiled.** MSVC has no `__builtin_ctz`. The header then uses the same bit scan loop as HLS. |

### 3.4 Input contract

All files are little-endian. All struct sizes are multiples of 8 B. `static_assert` lines in the header and `test_contract_sizes` in pytest lock the sizes.

| File | Content | Size for the full job |
|---|---|---|
| `job.bin` | 1 × `Job` | 40 B |
| `sat.bin` | n_sat × `Rec`, sorted by band | 29,018 × 168 B = 4.9 MB |
| `grp.bin` | n_grp × `Grp` | 1 × 191,488 B |
| `tab.bin` | n_band × n_grp × `Tab` (index = band × n_grp + group) | 60 to 100 bands × 518,400 B ≈ 30 to 50 MB (estimate: the 15-day job of 16,132 satellites has 67 bands) |
| `meta.json` | t0, dt, ids, names (host only) | ≈ 0.3 MB |

`Job` (40 B):

| Offset | Field | Type | Meaning |
|---|---|---|---|
| 0 | n_sat | u32 | Satellites in `sat.bin` |
| 4 | n_grp | u32 | Station groups |
| 8 | n_step | u32 | Steps in the job: Z × 86400 / dt |
| 12 | tail | u32 | Upper bound on the pass length in steps |
| 16 | dt_min | f32 | Step in minutes |
| 20 | n_band | u32 | Altitude bands. The backends use it only to check the size of `tab.bin`. |
| 24 | gmst0 | u64 | GMST82 at t0 (UT1), BAM |
| 32 | dgmst | u64 | GMST82 change per step, BAM |

`Rec` (168 B), one for each satellite:

| Offset | Field | Type | Meaning |
|---|---|---|---|
| 0 | a0[3] | u64 BAM | Mean anomaly, argument of perigee, RAAN at step 0 (secular part, float64 on the host) |
| 24 | da[3] | u64 BAM | Change per step of the same 3 angles |
| 48 | f[28] | f32 | `T0` (minutes from epoch to t0) and 27 SGP4 near-earth constants. Order: `T0 NODECF CC1 BC4 BC5 T2COF T3COF T4COF T5COF OMGCOF ETA XMCOF DELMO D2 D3 D4 SINMAO NO AO ECCO INCLO SINIO COSIO AYCOF XLCOF CON41 X1MTH2 X7THM1`. `BC4 = bstar × cc4`, `BC5 = bstar × cc5`. If `isimp = 1`, the host sets the terms that Vallado skips to 0. |
| 160 | band | u32 | Band index |
| 164 | pad | u32 | 0 |

`Sta` (56 B): `g[3]` station ECEF km (WGS-84), `e[3]`, `n[3]`, `u[3]` east/north/up unit vectors (geodetic), `smin`, `smax` = sin of the minimum and maximum mask elevation.

`Grp` (191,488 B): `Sta sta[128]`, `float mask[128][360]` (sin of the mask elevation for each 1° bin). Unused slots are 0.

`Tab` (518,400 B): `u32 in[16200][4]` (sure bits), `u32 mb[16200][4]` (maybe bits). Cell index = `latitude bin × 180 + longitude bin`. The latitude bins are 2° of geocentric latitude from −90°. The longitude bins are 2° from −180°.

### 3.5 Output contract

`pass.bin` is a sequence of blocks. Each block is `u64 kbase`, `u64 n`, then n records. P2, P3, and P4 write one block for each launch block. P5 writes one block for each kernel call. The record order in a block is not defined.

Record (u64):

| Bits | Field | Meaning |
|---|---|---|
| 63..44 | sat | Index into `sat.bin` (20 bits) |
| 43..30 | station | Global station index = group × 128 + slot (14 bits) |
| 29..13 | aos − kbase | AOS step minus the block base (17 bits) |
| 12..0 | duration | Visible steps (13 bits, saturates at 8,191) |

Rules:

1. A pass belongs to the launch block (and the window) that contains its AOS step. Only that call writes it.
2. If a pass is visible at step 0 of the job, its AOS step is 0.
3. If a pass is visible at the last step of the job, it ends at `n_step`. Thus `aos + duration = n_step` shows a cut pass.
4. One pass is one record: 8 B. The full job writes about 1.96 GB.

### 3.6 Why the data volume is small

| Choice | Effect |
|---|---|
| Backends write passes, not positions or samples | 1.96 GB instead of 3.76 × 10^10 × 12 B = 450 GB of positions. |
| One u64 for each pass, not two edge records | Half the size of an AOS/LOS event list. |
| AOS as an offset to the block base | 17 bits are sufficient. No 64-bit time field. |
| Records not sorted on the device | No device sort. The host sorts when it decodes. |
| Inputs are packed constants | 4.9 MB of satellite data. The device reads each record once for each step from cache. |

### 3.7 Algorithm

#### 3.7.1 SGP4 in float32 with BAM angles

1. The host runs `sgp4init` (python-sgp4 2.27, pure-Python `sgp4.model.Satrec`, WGS-72) for each satellite.
2. The host computes the 3 secular angles at step 0 in float64 and stores them as BAM: `a0 = BAM(x0 + rate × T0)`. It stores the change per step as `da = BAM(rate × dt)`.
3. The device computes each angle at step k as `a0 + k × da` in 64-bit integer math. The wrap at 2π is free and exact. The conversion to float32 occurs only after the wrap.
4. The device does the rest of SGP4 near-earth (Vallado 2006) in float32: drag terms, Kepler solver with 5 fixed Newton passes (step clamp 0.95), short-period terms.
5. Error codes 1, 4, and 6 follow Vallado. Any error code means "not visible" for that step.
6. Error code 2 has a different rule. The core returns 2 when the drag factor `tempa` is ≤ 0, or when the mean apogee radius `AO × tempa² × (1 + ECCO)` is less than 1 Earth radius. This condition means that the satellite has decayed. Vallado SGP4 has no stop for this condition, and python-sgp4 then returns positions with no physical meaning (for example a radius of 4 × 10^8 km). The golden reference applies the same rule (`alive` in `prep.py`).

Each step is a pure function of k. No state carries from one step to the next. Thus any order of (satellite, step) is correct, and each GPU thread or FPGA pipeline stage can start at any step.

#### 3.7.2 Frame

The device rotates TEME to ITRS with GMST82: `angle = gmst0 + k × dgmst` (BAM). The host computes `gmst0` from UT1 with Skyfield (`theta_GMST1982`, builtin IERS table). Polar motion is not applied.

#### 3.7.3 Mask test

For a station with ECEF position g and unit vectors e, n, u, and a satellite at ITRS position p:

1. `d = p − g`, `uu = u · d`, `dd = d · d`.
2. If `uu ≤ 0` or `uu² < smin² × dd`: not visible.
3. If `uu² ≥ smax² × dd`: visible (no azimuth needed).
4. Else: `az = atan2(e · d, n · d)`, bin = floor(az in degrees), visible if `uu² ≥ mask[bin]² × dd`.

With a flat mask (`smin = smax`), step 4 never runs. Thus the default 5° mask costs no `atan2`.

#### 3.7.4 Cell tables (pre-filter)

A test of all 117 stations at every step is not necessary. At one instant, a LEO satellite sees only a few stations.

1. For each cell, each station, and each band, the host computes the angle θ between the cell center and the station (geocentric).
2. The host uses the spherical horizon formula `λ(r, ε) = acos(ρ cos ε / r) − ε` (ρ = station radius, r = satellite radius, ε = elevation).
3. Maybe bit: `θ − 1.42° ≤ λ(r_max, ε_min − margin)`.
4. Sure bit: `θ + 1.42° ≤ λ(r_min, ε_max + margin)`. A sure bit clears the maybe bit.
5. 1.42° is the largest distance from a cell center to a cell corner. The margin is the angle between the geodetic and the geocentric up vector of the station (≤ 0.19°) + 0.01°.
6. The device ORs the sure bits and runs the exact test only for the maybe bits.

The tables are conservative. A sure bit is never wrong, and a missing bit is never a visible station. Section 8.3 gives the audit procedure that confirms this against float64 data.

#### 3.7.5 Altitude bands

One table for all satellites must use the lowest r_min and the highest r_max of the catalog. Then the maybe region is very wide. Measured on the 1-day job with one table: 15.3 maybe tests for each step, no sure bits, and 20.5 s on P2.

1. The host computes radius bounds for each satellite (`bounds` in `prep.py`). It reads the SGP4 mean elements `am`, `em`, `nm` at the epoch and at samples in the job that are not more than 1 day apart.
2. `r_hi = max(am × (1 + em)) + 30 km`. `r_lo = min(am × (1 − em)) − 30 km`. The 30 km covers the periodic terms of SGP4.
3. If a sample has an SGP4 error (decay), then `r_lo = 6378.135 km`.
4. The host sorts the satellites by r_lo and makes greedy bands: width ≤ 200 km, at least 64 satellites (`band_km`, `band_min`).
5. Each band gets its own table. `Rec.band` selects it.

Measured result on the 1-day job: 52 bands for 15,021 satellites. Maybe tests: 2.35 for each step, and 13.8 s on P2. The pass set is the same as with one table.

Two earlier rules were not conservative. Keep steps 1 to 3 as they are.

- A global r_min of perigee − 80 km failed for a satellite at 163 km that decayed during the day.
- The epoch apogee as r_hi failed for 18 satellites in 15 days (up to 118 km too low). A negative BSTAR makes the SGP4 mean apogee grow.

#### 3.7.6 Pass ownership, windows, and tail

1. A call covers steps [k0, k1) for one satellite and one group.
2. Before k0, the call computes the visibility at k0 − 1. A pass that is open at k0 belongs to the previous window, and this call ignores it.
3. For each step k in [k0, k1), a new visible station starts an owned pass (AOS = k).
4. After k1, the call continues only while it owns an open pass. It stops at `kmax = min(k1 + tail, n_step)`. At kmax it closes all owned passes.
5. The host computes `tail` as an upper bound on the pass length. For each satellite: `2 × (acos(6356 km / r_hi) + 0.004) / (w − ω_earth) / dt`. `tail` is the maximum of all satellites + 2 steps.
6. `w = nm × sqrt(1 − em) / (1 + em)^1.5` is the angular rate at apogee, the slowest point of the orbit. The host uses the lowest value of the samples of section 3.7.5.
7. 6356 km is less than the polar radius of the Earth. 0.004 rad covers the angle between the geodetic and the geocentric horizon.

This rule gives each pass exactly once, with no merge step, for any window size. The GPU uses windows of 3,600 steps to have sufficient threads (n_sat × 24 threads for each 1-day launch block).

An earlier formula used the mean motion and the equatorial radius. It was not an upper bound for eccentric orbits: an object with e = 0.19 had passes of 2,680 steps with `tail` = 2,361. `test_pass.py` now has 3 synthetic objects with e = 0.19 to 0.22. Their longest passes are 2,635 to 2,956 steps (44 to 49 min).

#### 3.7.7 Launch blocks

All backends cover the job in launch blocks of 86,400 steps. This keeps the AOS offset in 17 bits, keeps one GPU launch short (the Windows TDR limit is 2 s), and limits the output buffer. `svcpu`, `svcuda`, and the HLS test bench accept a different block length as the third argument. The tests use this argument.

### 3.8 Accuracy and approximations

| Item | Effect | Status |
|---|---|---|
| float32 SGP4 + BAM angles + Kepler solver with 5 fixed passes | Position error for all 15,021 LEO satellites during 15 days: median 1.3 m, p99.9 34 m, maximum 129 m (169 m with elements that are 10 days older) | Accepted |
| GMST82 linear over the job | The quadratic term is < 10^-8 s over 15 days | Accepted |
| UT1 − UTC fixed at t0 | Drift up to 4.5 ms over 15 days (measured with the Skyfield IERS table): about 2 m | Accepted |
| No polar motion | < 15 m station shift | Accepted |
| Sampled 1 s grid | AOS and LOS have up to 1 s error by definition | Requested by the user |
| Platform math (FMA, `sinf` ulp, `atan2f` 3 ulp on CUDA) | ±1 step on about 0.05 % of passes | Accepted. Tests allow ±1 step. |
| Stop after decay (error 2 rule of section 3.7.1) | No passes after the mean apogee is below the ground | Accepted. Golden uses the same rule. |

### 3.9 Design decisions

| Decision | Reason | Rejected alternative |
|---|---|---|
| One header for 4 compilers | One place for math bugs. Fewest lines. | One port for each language (4× the code, 4× the bugs). |
| Rust calls the C++ core by FFI | Same numbers as GPU and FPGA. Rust gives safe I/O and threads. | Rust port of the math (a second math source). |
| Host does `sgp4init` in Python | python-sgp4 is the trusted implementation. Backends stay small. | `sgp4init` on each platform. |
| float32 + 64-bit BAM angles | Metal has no double. GeForce FP64 is slow. The measured error is small (section 3.8). | float64 everywhere. Double-float tricks. |
| Pass records, not edges | 8 B per pass instead of 16 B. | AOS and LOS edge records. |
| Ownership + tail | No merge of partial passes. Any window size works. | Overlapping windows with a host merge. |
| Sure/maybe tables + bands | About 2.4 tests per step instead of 117. | Test all stations. One global table. Per-satellite tables (too much memory). |
| Contiguous bands in `sat.bin` | The FPGA loads one table for each call. GPU warps share a table. | Per-satellite table index on the FPGA. |
| MLX for Metal | No Xcode project, no Objective-C. About 45 lines. | metal-cpp or Swift host. |
| PYNQ host in Python | About 45 lines. Same decoder as the Mac. | Rust UIO driver (more code, no gain in this phase). |
| HLS kernel is a linear chain of 5 processes | A fork and join of streams can deadlock in a pipeline that cannot flush. | Split into a header stream and a task stream that join again. |
| HLS ports are raw 32-bit and 64-bit words | Vitis HLS cannot copy a struct of more than 8,192 bits from an AXI4 master port. | `gp = grp[g]` struct copies. |
| Vivado / Vitis 2024.1 + PYNQ v3.1 | UG973 2024.1 lists Windows 10 22H2. The PYNQ v3.1 ZCU104 image uses Vivado 2024.1. | 2022.1 + PYNQ v3.0.1 (UG973 2022.1 lists Windows 10 only to 21H1). A release after 2024.1 (the PYNQ v3.1 image is made with 2024.1). |

---

## 4. Project layout

```text
sgp4pass/                       new repository (not this research folder)
├── AGENTS.md                   rules for coding agents (section 13)
├── README.md                   short: what, how to run, measured numbers
├── .gitignore                  see below
├── docs/PLAN.md                a copy of this plan
├── core/
│   ├── sgp4vis.h               the only math source                         ≈ 180 lines
│   └── cpu.cpp                 C ABI for Rust and for pytest (ctypes)       ≈ 15 lines
├── py/
│   ├── pyproject.toml
│   ├── .python-version         one line: 3.12
│   ├── uv.lock                 written by `uv sync` (M0). Commit it.
│   ├── sv/
│   │   ├── __init__.py         empty
│   │   ├── __main__.py         CLI: fetch, prep, ref, csv, cmp, metal       ≈ 45 lines
│   │   ├── fetch.py            CelesTrak, Space-Track, Brahe stations       ≈ 40 lines
│   │   ├── prep.py             SGP4 init, pack, stations, masks, tables     ≈ 170 lines
│   │   ├── ref.py              P1 float64 golden                            ≈ 35 lines
│   │   ├── post.py             decode, compare, CSV                         ≈ 50 lines
│   │   └── metal.py            P3 MLX backend                               ≈ 45 lines
│   └── tests/
│       ├── conftest.py         catalog path, test start time, core library
│       ├── test_pos.py         position error, radius bounds, catalog formats
│       └── test_pass.py        contract sizes, P2 and P3 against golden, golden against Skyfield
├── rust/
│   ├── Cargo.toml
│   ├── Cargo.lock              written by `cargo build` (M3). Commit it.
│   ├── build.rs                compiles core/cpu.cpp with the cc crate
│   └── src/main.rs             P2: rayon over satellites                    ≈ 45 lines
├── cuda/
│   ├── svcuda.cu               P4                                           ≈ 60 lines
│   └── build.bat               Windows build command for P4                 5 lines
├── fpga/
│   ├── hls/
│   │   ├── sv_hls.cpp          P5 kernel (dataflow)                         ≈ 175 lines
│   │   ├── tb.cpp              C simulation test bench                      ≈ 30 lines
│   │   ├── run_hls.tcl         csim, csynth, cosim, export
│   │   └── mock/hls_stream.h   Mac-only stand-in for C simulation
│   ├── vivado/bd.tcl           Zynq MPSoC + N kernels, bitstream, hwh       ≈ 40 lines
│   └── pynq/svfpga.py          P5 host on the board                         ≈ 45 lines
├── data/                       git-ignored: catalog.json, catalog.txt, groundstations/, masks.json, masks.txt
└── runs/                       git-ignored: one folder for each job, and pytest/
```

Total: about 1,180 lines of code, tests, and scripts (the two lock files not included). If you add a file that is not in this tree, give the reason in the pull request.

`.gitignore`:

```text
data/
runs/
.cache/
target/
.venv/
__pycache__/
.pytest_cache/
*.exe
*.exp
*.lib
*.jou
*.log
*.rpt
.Xil/
fpga/hls/sv_prj/
fpga/hls/job/
fpga/vivado/sv/
fpga/vivado/sv.bit
fpga/vivado/sv.hwh
```

---

## 5. Machines, tools, and versions

### 5.1 Mac (main development machine)

| Tool | Version used for section 0.2 | Install |
|---|---|---|
| macOS 26 + Xcode command line tools | Apple clang 21.0 | `xcode-select --install` |
| Xcode | 26.5 (installed on the test Mac) | Not verified as necessary. MLX compiles the kernel at run time with the Metal framework of macOS. Install Xcode only if `python -m sv metal` reports a Metal compiler error. |
| uv | current | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Python | 3.12 (`py/.python-version`). The measurements of section 0.2 used 3.11.15. The clean-room check used 3.12.12. | `uv python install 3.12` |
| python packages | sgp4 2.27, skyfield 1.55, numpy 2.4, pytest 9. For P3: mlx 0.32.5. | M0: `cd py && uv sync --extra dev`. M4 adds MLX: `uv sync --extra metal --extra dev`. Do not install MLX before M4. |
| Rust | stable (1.100 used) | `curl https://sh.rustup.rs -sSf \| sh -s -- -y --no-modify-path` |

Storage rule: keep all caches and build outputs in the repository folder (for example on an external drive). Before you install or build, set these variables in each shell (or in your shell profile):

```sh
cd sgp4pass                                   # repository root
export UV_CACHE_DIR=$PWD/.cache/uv            # uv downloads
export UV_PYTHON_INSTALL_DIR=$PWD/.cache/python   # Python versions that uv installs
export CARGO_HOME=$PWD/.cache/cargo           # crates
export RUSTUP_HOME=$PWD/.cache/rustup         # Rust toolchains. Set it before you install rustup.
export PATH=$CARGO_HOME/bin:$PATH
```

The Rust install command asks no questions and does not change the shell profile. If the Mac already has Rust in the home folder, the command installs a second copy into the new `RUSTUP_HOME`. This is correct.

`uv sync` puts the environment in `py/.venv`. `cargo` puts the build in `rust/target`. pytest puts its job folders in `runs/pytest` (`pyproject.toml`).

### 5.2 Win10 PC (CUDA and Vivado)

| Tool | Version | Note |
|---|---|---|
| Windows 10 22H2 | — | Microsoft support ended on 2025-10-14. |
| NVIDIA driver | current Game Ready or Studio | |
| CUDA Toolkit | 13.x (12.x also works) | sm_86 for the RTX 3080 Ti. Check that the release notes of your CUDA version list Windows 10. |
| Visual Studio 2022 Build Tools | "Desktop development with C++" | Host compiler for nvcc |
| Vitis (unified installer, includes Vivado and Vitis HLS) | **2024.1** | UG973 2024.1 lists "Windows 10.0 22H2 Update". Install to `C:\Xilinx`. Select "Vitis" and the Zynq UltraScale+ MPSoC devices. The XCZU7EV is in the free Standard edition. |
| ZCU104 board files | `xilinx.com:zcu104:part0:1.1` | In the Vivado Tcl console: `get_board_parts *zcu104*`. If the result is empty, install the board from Tools → Vivado Store → Boards. |
| OpenSSH Server | Windows optional feature | For remote builds from the Mac (section 9.2). The default shell must stay `cmd.exe`. |
| Git for Windows | current | For the repository clone |
| Repository path | `C:\sgp4pass` | A short path prevents the 260-character path limit in Vivado. |

### 5.3 ZCU104

| Item | Value |
|---|---|
| Device | XCZU7EV-2FFVC1156: 230K LUTs, 1,728 DSP, 312 BRAM36 (11 Mb), 96 URAM (27 Mb) |
| PS memory | 2 GB DDR4 (64-bit) |
| Image | The newest v3.1.x ZCU104 image (PYNQ v3.1, built with Vivado 2024.1) from https://www.pynq.io/boards.html |
| SD card | 16 GB or more (the PYNQ minimum is 8 GB) |
| Boot switches | SW6 for SD boot: DIP 1 = ON, DIP 2, 3, 4 = OFF |
| Access | Ethernet. SSH user `xilinx`, default password `xilinx` (section 9.3, step 11). The address comes from DHCP. With a direct cable to the PC, the board uses the static address 192.168.2.99. |
| Python | PYNQ is in a virtual environment and needs root. Use `sudo bash -lc '...'` (section 9.3, step 13): a root login shell reads `/etc/profile.d/pynq_venv.sh`. |
| Power | About 20 W for the board (estimate). Measure with a wall meter (section 8.4). |

### 5.4 Source sync between the machines

1. The Mac is the only place where you edit code.
2. Push to the remote of the new repository from the Mac. Pull on the PC.
3. Copy files to the PC and to the board with `scp`. Windows OpenSSH has no `rsync`.
4. Data files and job folders are not in git. Copy them with `scp -r`.

---

## 6. Code

The listings in 6.1 to 6.16 are the exact files that section 0.2 tested, except where the heading says "not compiled" or "not run". Copy them into the new repository. Change them only through the milestones in section 7.

### 6.1 `core/sgp4vis.h` (tested: clang, Metal, HLS C simulation)

```cpp
// sgp4vis.h - the only math source. Compiles as C++14 or newer (CPU, Vitis HLS), CUDA C++, and Metal.
// float32 + uint64 only (Metal has no double). Units: km, minutes, radians.
#pragma once
#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
typedef ulong u64; typedef uint u32; typedef long i64;
#define SV_FN inline
#define SV_G device
#define SV_T thread
#define SV_SINCOS(x, s, c) (s = sincos((x), c))
#define SV_CTZ(m) ctz(m)
#define sinf sin
#define cosf cos
#define sqrtf sqrt
#define atan2f atan2
#define rintf rint
#elif defined(__CUDACC__)
typedef unsigned long long u64; typedef unsigned int u32; typedef long long i64;
#define SV_FN __device__ inline
#define SV_G
#define SV_T
#define SV_SINCOS(x, s, c) sincosf((x), &(s), &(c))
#define SV_CTZ(m) (__ffs(m) - 1)
#else
#include <cmath>
#include <cstdint>
typedef uint64_t u64; typedef uint32_t u32; typedef int64_t i64;
#define SV_FN static inline
#define SV_G
#define SV_T
#define SV_SINCOS(x, s, c) ((s) = sinf(x), (c) = cosf(x))
#if defined(__SYNTHESIS__) || defined(_MSC_VER)   // Vitis HLS, MSVC: no __builtin_ctz, a fixed 32-step scan
static inline int sv_ctz(u32 m) { int n = 32; for (int i = 31; i >= 0; i--) {
#pragma HLS UNROLL
  if ((m >> i) & 1u) n = i; } return n; }
#define SV_CTZ(m) sv_ctz(m)
#else
#define SV_CTZ(m) __builtin_ctz(m)
#endif
#endif

#define SV_KITER 5    // fixed Kepler Newton passes
#define SV_NB 90      // geocentric latitude bins, 2 deg
#define SV_NL 180     // longitude bins, 2 deg
#define SV_NS 128     // stations per group
#define SV_W 4        // 32-bit words per station bit set

// Input contract (little-endian, packed by py/sv/prep.py). Angles in BAM: 2^64 = 2*pi.
enum { T0, NODECF, CC1, BC4, BC5, T2COF, T3COF, T4COF, T5COF, OMGCOF, ETA, XMCOF, DELMO,
       D2, D3, D4, SINMAO, NO, AO, ECCO, INCLO, SINIO, COSIO, AYCOF, XLCOF, CON41, X1MTH2,
       X7THM1, NF };
struct Job { u32 n_sat, n_grp, n_step, tail; float dt_min; u32 n_band; u64 gmst0, dgmst; };  // 40 B
struct Rec { u64 a0[3], da[3]; float f[NF]; u32 band, pad; };  // 168 B. a: mean anomaly, argp, node
struct Sta { float g[3], e[3], n[3], u[3], smin, smax; };   // 56 B. ECEF km, ENU unit vectors
struct Grp { Sta sta[SV_NS]; float mask[SV_NS][360]; };     // per station group. mask = sin(min el)
struct Tab { u32 in[SV_NB * SV_NL][SV_W], mb[SV_NB * SV_NL][SV_W]; };  // per (band, group): sure, maybe

static_assert(sizeof(Job) == 40 && sizeof(Rec) == 168 && sizeof(Sta) == 56, "contract layout");
static_assert(sizeof(Grp) == 191488 && sizeof(Tab) == 518400, "contract layout");

SV_FN float sv_bam(u64 b) { return (float)(i64)b * 3.40612158e-19f; }      // [-pi, pi)
SV_FN float sv_wrap(float x) { return x - 6.28318531f * rintf(x * 0.159154943f); }

// SGP4 near-earth (Vallado 2006), TEME km at step k. Returns the Vallado error code (0 = ok).
SV_FN int sv_pos(SV_G const Rec* r, u32 k, float dt_min, SV_T float* p) {
  SV_G const float* f = r->f;
  float t = f[T0] + (float)k * dt_min, t2 = t * t, t3 = t2 * t, t4 = t3 * t;
  float xmdf = sv_bam(r->a0[0] + (u64)k * r->da[0]);
  float argpdf = sv_bam(r->a0[1] + (u64)k * r->da[1]);
  float nodem = sv_bam(r->a0[2] + (u64)k * r->da[2]) + f[NODECF] * t2;
  float dmt = 1.0f + f[ETA] * cosf(xmdf);
  float tmp = f[OMGCOF] * t + f[XMCOF] * (dmt * dmt * dmt - f[DELMO]);   // 0 if isimp
  float mm = xmdf + tmp, argpm = argpdf - tmp;
  float tempa = 1.0f - f[CC1] * t - f[D2] * t2 - f[D3] * t3 - f[D4] * t4;
  float tempe = f[BC4] * t + f[BC5] * (sinf(mm) - f[SINMAO]);
  float templ = f[T2COF] * t2 + f[T3COF] * t3 + t4 * (f[T4COF] + t * f[T5COF]);
  float am = f[AO] * tempa * tempa, em = f[ECCO] - tempe;
  if (!(tempa > 0.0f && am * (1.0f + f[ECCO]) >= 1.0f)) return 2;   // no orbit: mean apogee below the ground
  if (!(em < 1.0f && em >= -0.001f)) return 1;
  em = em < 1e-6f ? 1e-6f : em;
  mm += f[NO] * templ;
  float sa, ca; SV_SINCOS(sv_wrap(argpm), sa, ca);
  float axnl = em * ca, it = 1.0f / (am * (1.0f - em * em)), aynl = em * sa + it * f[AYCOF];
  float u = sv_wrap(mm + argpm + it * f[XLCOF] * axnl), eo1 = u, s = 0.0f, c = 1.0f;
  for (int i = 0; i < SV_KITER; i++) {        // s, c keep sin/cos of the last pass start (Vallado)
    SV_SINCOS(eo1, s, c);
    float d = (u - aynl * c + axnl * s - eo1) / (1.0f - c * axnl - s * aynl);
    eo1 += d > 0.95f ? 0.95f : (d < -0.95f ? -0.95f : d);
  }
  float ecose = axnl * c + aynl * s, esine = axnl * s - aynl * c, el2 = axnl * axnl + aynl * aynl;
  float pl = am * (1.0f - el2);
  if (pl < 0.0f) return 4;
  float rl = am * (1.0f - ecose), betal = sqrtf(1.0f - el2), q = esine / (1.0f + betal);
  float sinu = am / rl * (s - aynl - axnl * q), cosu = am / rl * (c - axnl + aynl * q);
  float su = atan2f(sinu, cosu), sin2u = (cosu + cosu) * sinu, cos2u = 1.0f - 2.0f * sinu * sinu;
  float t1 = 0.000541308f / pl, t2p = t1 / pl;                         // 0.5 * J2 (WGS-72)
  float mrt = rl * (1.0f - 1.5f * t2p * betal * f[CON41]) + 0.5f * t1 * f[X1MTH2] * cos2u;
  su -= 0.25f * t2p * f[X7THM1] * sin2u;
  float xnode = sv_wrap(nodem) + 1.5f * t2p * f[COSIO] * sin2u;
  float xinc = f[INCLO] + 1.5f * t2p * f[COSIO] * f[SINIO] * cos2u;
  float ss, cs, sn, cn, si, ci;
  SV_SINCOS(su, ss, cs); SV_SINCOS(xnode, sn, cn); SV_SINCOS(xinc, si, ci);
  float rk = mrt * 6378.135f;
  p[0] = rk * (-sn * ci * ss + cn * cs);
  p[1] = rk * (cn * ci * ss + sn * cs);
  p[2] = rk * (si * ss);
  return mrt >= 1.0f ? 0 : 6;                      // a NaN radius is also error 6
}

// Elevation test against the azimuth mask. p is ITRS km.
SV_FN bool sv_test(SV_G const Sta* st, SV_G const float* mask, SV_T const float* p) {
  float d0 = p[0] - st->g[0], d1 = p[1] - st->g[1], d2 = p[2] - st->g[2];
  float uu = st->u[0] * d0 + st->u[1] * d1 + st->u[2] * d2, dd = d0 * d0 + d1 * d1 + d2 * d2;
  if (uu <= 0.0f || uu * uu < st->smin * st->smin * dd) return false;
  if (uu * uu >= st->smax * st->smax * dd) return true;
  float az = atan2f(st->e[0] * d0 + st->e[1] * d1 + st->e[2] * d2,
                   st->n[0] * d0 + st->n[1] * d1 + st->n[2] * d2);
  int bin = (int)((az < 0.0f ? az + 6.28318531f : az) * 57.2957795f);
  float sm = mask[bin > 359 ? 359 : bin];
  return uu * uu >= sm * sm * dd;
}

// ITRS position (km) and table cell of one satellite at step k. Returns false on any SGP4 error.
SV_FN bool sv_itrs(SV_G const Rec* r, u32 k, SV_G const Job* jb, SV_T float* p, SV_T u32* cell) {
  if (sv_pos(r, k, jb->dt_min, p) != 0) return false;
  float sg, cg; SV_SINCOS(sv_bam(jb->gmst0 + (u64)k * jb->dgmst), sg, cg);
  float x = cg * p[0] + sg * p[1];                          // TEME -> ITRS (GMST82, no polar motion)
  p[1] = -sg * p[0] + cg * p[1]; p[0] = x;
  int b = (int)((atan2f(p[2], sqrtf(p[0] * p[0] + p[1] * p[1])) + 1.57079633f) * 28.6478898f);
  int l = (int)((atan2f(p[1], p[0]) + 3.14159265f) * 28.6478898f);
  *cell = (u32)((b < 0 ? 0 : (b >= SV_NB ? SV_NB - 1 : b)) * SV_NL + (l < 0 ? 0 : (l >= SV_NL ? SV_NL - 1 : l)));
  return true;
}

// Visible-station bits of one satellite at step k for one station group.
SV_FN void sv_bits(SV_G const Rec* r, u32 k, SV_G const Job* jb, SV_G const Grp* gp, SV_G const Tab* tb,
                   SV_T u32* bits) {
  for (int w = 0; w < SV_W; w++) bits[w] = 0u;
  float p[3]; u32 cell;
  if (!sv_itrs(r, k, jb, p, &cell)) return;                 // any SGP4 error => not visible
  for (int w = 0; w < SV_W; w++) {
    bits[w] = tb->in[cell][w];
    for (u32 m = tb->mb[cell][w]; m != 0u; m &= m - 1u) {
      int j = w * 32 + SV_CTZ(m);
      if (sv_test(&gp->sta[j], gp->mask[j], p)) bits[w] |= 1u << (j & 31);
    }
  }
}

// Output contract: one u64 per pass = sat:20 | station:14 | aos-kbase:17 | duration:13 (steps).
// aos = first visible step, duration = visible step count. This call owns the passes with aos
// in [k0, k1). It follows them to their set, but not past kmax. kbase is the launch start step.
SV_FN u64 sv_rec(u32 s, u32 sta, u32 aos, u32 dur) {
  return ((u64)s << 44) | ((u64)sta << 30) | ((u64)aos << 13) | (u64)(dur < 8191u ? dur : 8191u);
}

template <class Sink>
SV_FN void sv_window(SV_G const Job* jb, SV_G const Rec* sat, SV_G const Grp* grp, SV_G const Tab* tab,
                     u32 s, u32 g, u32 k0, u32 k1, u32 kmax, u32 kbase, SV_T Sink& out) {
  SV_G const Rec* r = sat + s;
  SV_G const Grp* gp = grp + g;
  SV_G const Tab* tb = tab + r->band * jb->n_grp + g;
  u32 prev[SV_W] = {0u, 0u, 0u, 0u}, own[SV_W] = {0u, 0u, 0u, 0u}, cur[SV_W], aos[SV_NS], sta0 = g * SV_NS;
  if (k0 > 0u) sv_bits(r, k0 - 1u, jb, gp, tb, prev);
  for (u32 k = k0; k <= kmax; k++) {
    if (k >= k1 && (own[0] | own[1] | own[2] | own[3]) == 0u) break;
    if (k < kmax) sv_bits(r, k, jb, gp, tb, cur);
    else for (int w = 0; w < SV_W; w++) cur[w] = 0u;       // close owned passes at kmax
    for (int w = 0; w < SV_W; w++) {
      u32 up = k < k1 ? cur[w] & ~prev[w] : 0u, dn = prev[w] & ~cur[w] & own[w];
      for (u32 m = up; m != 0u; m &= m - 1u) aos[w * 32 + SV_CTZ(m)] = k;
      for (u32 m = dn; m != 0u; m &= m - 1u) {
        u32 j = w * 32 + SV_CTZ(m), dur = k - aos[j];
        out.push(sv_rec(s, sta0 + j, aos[j] - kbase, dur));
      }
      own[w] = (own[w] | up) & ~dn;
      prev[w] = cur[w];
    }
  }
}
```

### 6.2 `core/cpu.cpp` (tested)

```cpp
// cpu.cpp - C ABI shim over sgp4vis.h for the Rust host. One call = one satellite, one launch.
#include "sgp4vis.h"
#include <cstddef>
struct CapSink { u64* p; size_t n, cap; void push(u64 x) { if (n < cap) p[n] = x; n++; } };
// Returns the pass count. If the count is more than cap, the caller grows the buffer and calls again.
extern "C" size_t sv_cpu(const Job* jb, const Rec* sat, const Grp* grp, const Tab* tab, u32 s, u32 g, u32 k0, u32 k1,
                         u64* out, size_t cap) {
  CapSink o{out, 0, cap};
  u32 kmax = k1 + jb->tail < jb->n_step ? k1 + jb->tail : jb->n_step;
  sv_window(jb, sat, grp, tab, s, g, k0, k1, kmax, k0, o);
  return o.n;
}

// Test hook: one SGP4 position (TEME km). Used by py/tests/test_pos.py through ctypes.
extern "C" int sv_pos_c(const Rec* r, u32 k, float dt_min, float* p) { return sv_pos(r, k, dt_min, p); }
```

### 6.3 `py/pyproject.toml` (tested)

```toml
[project]
name = "sv"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["sgp4==2.27", "skyfield>=1.53", "numpy>=2"]

[project.optional-dependencies]
metal = ["mlx>=0.32; sys_platform == 'darwin'"]
dev = ["pytest>=8"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = [".", "tests"]
addopts = "--basetemp=../runs/pytest"      # test jobs stay in the git-ignored runs/ folder
```

### 6.4 `py/sv/prep.py` (tested)

```python
"""prep: catalog + stations + masks -> job.bin, sat.bin, grp.bin, tab.bin, meta.json (the input contract)."""
import json, math
from pathlib import Path
import numpy as np
from sgp4 import omm
from sgp4.api import jday
from sgp4.model import Satrec
from skyfield.api import load
from skyfield.sgp4lib import theta_GMST1982

TAU, RE, NB, NL, NS, W = 2 * math.pi, 6378.135, 90, 180, 128, 4
F = ('T0 NODECF CC1 BC4 BC5 T2COF T3COF T4COF T5COF OMGCOF ETA XMCOF DELMO D2 D3 D4 SINMAO '
     'NO AO ECCO INCLO SINIO COSIO AYCOF XLCOF CON41 X1MTH2 X7THM1').split()
REC = np.dtype([('a0', '<u8', 3), ('da', '<u8', 3), ('f', '<f4', len(F)), ('band', '<u4'), ('pad', '<u4')])  # 168 B
STA = np.dtype([(k, '<f4', 3) for k in 'genu'] + [('smin', '<f4'), ('smax', '<f4')])       # 56 B
GRP = np.dtype([('sta', STA, NS), ('mask', '<f4', (NS, 360))])                            # 191,488 B
TAB = np.dtype([('in', '<u4', (NB * NL, W)), ('mb', '<u4', (NB * NL, W))])                 # 518,400 B
JOB = np.dtype([('n_sat', '<u4'), ('n_grp', '<u4'), ('n_step', '<u4'), ('tail', '<u4'),
                ('dt_min', '<f4'), ('n_band', '<u4'), ('gmst0', '<u8'), ('dgmst', '<u8')])  # 40 B


def bam(x):  # radians -> binary angle (2^64 = 2*pi)
    return int((x / TAU) % 1.0 * 2.0**64) & (2**64 - 1)


def load_sats(path, cls=Satrec):
    """OMM JSON (CelesTrak or Space-Track) or 3-line TLE (3LE) -> list of (norad_id, Satrec)."""
    text = Path(path).read_text()
    if not text.lstrip().startswith('['):                           # 3LE: name, line 1, line 2
        L = [x for x in text.splitlines() if x.strip()]
        return [(s.satnum, s) for s in (cls.twoline2rv(L[i + 1], L[i + 2]) for i in range(0, len(L), 3))]
    out, rows = [], json.loads(text)
    for f in rows:
        try: s = cls(); omm.initialize(s, f); out.append((int(f['NORAD_CAT_ID']), s))
        except (KeyError, TypeError, ValueError): pass              # a field is missing, null, or malformed
    if len(out) < len(rows): print(f'load_sats: skipped {len(rows) - len(out)} bad OMM records of {len(rows)}')
    return out


def is_leo(s):  # LEO rule of this tool: > 11.25 rev/day and e < 0.25; near-earth SGP4 only
    return s.no_kozai * 1440 / TAU > 11.25 and s.ecco < 0.25 and s.method == 'n' and s.error == 0


def alive(s, t):
    """False if the SGP4 drag model has put the mean apogee below the ground at t minutes from the epoch.
    The core returns error 2 for such a step. Vallado SGP4 does not stop there, but its positions have no meaning."""
    x = 1 - s.cc1 * t - s.d2 * t**2 - s.d3 * t**3 - s.d4 * t**4
    return (x > 0) & ((s.xke / s.no_unkozai) ** (2 / 3) * x * x * (1 + s.ecco) >= 1)


def bounds(s, jd, fr, days):
    """One satellite in the job: lowest radius, highest radius (km), lowest angular rate at apogee (rad/min).
    Source: SGP4 mean elements at the epoch and about once a day in the job. 30 km covers the periodic terms."""
    q, err = [((s.xke / s.no_unkozai) ** (2 / 3), s.ecco, s.no_unkozai)], False
    for x in np.linspace(0, days, int(days) + 2):
        err = not alive(s, (jd - s.jdsatepoch + fr - s.jdsatepochF + x) * 1440) or s.sgp4(jd, fr + x)[0] != 0
        if err: break                                      # decay: the radius can go down to the ground
        q.append((s.am, s.em, s.nm))
    a, e, n = np.array(q).T
    return (RE if err else RE * (a * (1 - e)).min() - 30, RE * (a * (1 + e)).max() + 30,
            (n * np.sqrt(1 - e) / (1 + e) ** 1.5).min())


def pack(s, t0_min, dt_min):
    g = lambda k: 0.0 if s.isimp else getattr(s, k)       # terms Vallado skips when isimp == 1
    v = dict(T0=t0_min, NODECF=s.nodecf, CC1=s.cc1, BC4=s.bstar * s.cc4, BC5=s.bstar * g('cc5'),
             T2COF=s.t2cof, T3COF=g('t3cof'), T4COF=g('t4cof'), T5COF=g('t5cof'),
             OMGCOF=g('omgcof'), ETA=s.eta, XMCOF=g('xmcof'), DELMO=s.delmo, D2=g('d2'),
             D3=g('d3'), D4=g('d4'), SINMAO=s.sinmao, NO=s.no_unkozai,
             AO=(s.xke / s.no_unkozai) ** (2 / 3), ECCO=s.ecco, INCLO=s.inclo,
             SINIO=math.sin(s.inclo), COSIO=math.cos(s.inclo), AYCOF=s.aycof, XLCOF=s.xlcof,
             CON41=s.con41, X1MTH2=s.x1mth2, X7THM1=s.x7thm1)
    a = [(s.mo, s.mdot), (s.argpo, s.argpdot), (s.nodeo, s.nodedot)]
    return ([bam(x + r * t0_min) for x, r in a], [bam(r * dt_min) for _, r in a], [v[k] for k in F])


def load_stations(paths):
    """Brahe-style GeoJSON points [lon, lat, height above the WGS-84 ellipsoid in m] -> (key, lat_deg, lon_deg, alt_km)."""
    out = []
    for p in paths:
        for ft in json.loads(Path(p).read_text())['features']:
            c = ft['geometry']['coordinates']
            out.append((ft['properties'].get('provider', Path(p).stem) + ':' + ft['properties']['name'],
                        c[1], c[0], (c[2] if len(c) > 2 else 0.0) / 1000.0))
    return out


def load_masks(path, st):
    """masks.json -> one array of 360 minimum elevations (degrees) for each station. Default: 5 degrees."""
    m = json.loads(Path(path).read_text()) if path else {}
    assert set(m) <= {s[0] for s in st}, f'masks: unknown station keys {sorted(set(m) - {s[0] for s in st})}'
    out = [np.asarray(m.get(s[0], 5.0), float) for s in st]
    for s, v in zip(st, out):
        assert v.shape in ((), (360,)) and (v >= 0).all() and (v <= 90).all(), f'mask {s[0]}: 1 or 360 numbers in [0, 90]'
    return [np.broadcast_to(v, (360,)) for v in out]


def station(lat, lon, alt):
    """WGS-84 geodetic -> ECEF km, ENU unit vectors, geocentric unit vector, radius, up tilt."""
    a, e2 = 6378.137, 0.00669437999014
    p, l = math.radians(lat), math.radians(lon)
    N = a / math.sqrt(1 - e2 * math.sin(p) ** 2)
    g = np.array([(N + alt) * math.cos(p) * math.cos(l), (N + alt) * math.cos(p) * math.sin(l),
                  (N * (1 - e2) + alt) * math.sin(p)])
    u = np.array([math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p)])
    e = np.array([-math.sin(l), math.cos(l), 0.0])
    rho = np.linalg.norm(g)
    return g, e, np.cross(u, e), u, g / rho, rho, math.acos(min(1.0, float(u @ g / rho)))


def tables(geo, rho, tilt, el_min, el_max, r_min, r_max):
    """Conservative cell tables. sure: visible from every point of the cell; maybe: test needed."""
    bl = np.radians(np.arange(NB) * 2 - 89.0)[:, None]
    ll = np.radians(np.arange(NL) * 2 - 179.0)[None, :]
    c = np.stack([np.cos(bl) * np.cos(ll), np.cos(bl) * np.sin(ll), np.sin(bl) + 0 * ll], -1).reshape(-1, 3)
    th = np.arccos(np.clip(c @ geo.T, -1, 1))                    # cell centre -> station angle
    hd, m = math.radians(1.42), tilt + math.radians(0.01)         # cell half-diagonal, margin
    lam = lambda r, el: np.arccos(np.clip(rho * np.cos(el) / r, -1, 1)) - el
    sure = th + hd <= lam(r_min, el_max + m)
    maybe = (th - hd <= lam(r_max, el_min - m)) & ~sure
    bits = lambda b: np.packbits(np.pad(b, ((0, 0), (0, NS - b.shape[1]))), axis=1,
                                 bitorder='little').view('<u4')
    return bits(sure), bits(maybe)


def prep(cat, station_files, mask_file, t0_utc, days, dt_s, out, keep=lambda i: True, band_km=200.0, band_min=64):
    t0 = load.timescale(builtin=True).utc(*t0_utc)       # t0_utc = (y, m, d, h, mi, s), UTC
    jd, fr = jday(*t0_utc)
    dt_min, n_step = dt_s / 60.0, int(round(days * 86400 / dt_s))
    sats = [(i, s) for i, s in load_sats(cat) if is_leo(s) and keep(i)]
    st = load_stations(station_files)
    assert sats and st, 'no LEO satellites or no stations: check the catalog and the station files'
    assert len(sats) < 2**20 - 1 and len(st) <= 16384 and n_step < 2**30, \
        'contract limits: satellites < 1,048,575, stations <= 16,384, steps < 2^30'
    lo, hi, rate = np.array([bounds(s, jd, fr, days) for _, s in sats]).T    # radius bounds over the job (km)
    # tail >= longest possible pass: horizon arc (polar radius, 0 deg mask) / slowest rate against the earth
    tail = int(np.ceil((2 * (np.arccos(6356.0 / hi) + 0.004) / (rate - TAU / 1436.07)).max() / dt_min)) + 2
    assert tail <= 8191, f'the longest possible pass is {tail} steps, the limit is 8191: use a larger step'
    sats_o = np.argsort(lo, kind='stable'); band, b0 = np.zeros(len(sats), int), 0
    for n in range(1, len(sats_o)):     # greedy altitude bands: width <= band_km, size >= band_min
        if max(hi[sats_o[b0:n + 1]]) - lo[sats_o[b0]] > band_km and n - b0 >= band_min:
            b0 = n; band[n] = band[n - 1] + 1
        else: band[n] = band[n - 1]
    sats, lo, hi, n_band = [sats[k] for k in sats_o], lo[sats_o], hi[sats_o], int(band[-1]) + 1
    recs = np.zeros(len(sats), REC)
    for n, (_, s) in enumerate(sats):
        a0, da, f = pack(s, ((jd - s.jdsatepoch) + (fr - s.jdsatepochF)) * 1440, dt_min)
        recs[n] = (a0, da, f, band[n], 0)
    masks, n_grp = load_masks(mask_file, st), (len(st) + NS - 1) // NS
    grps, tabs = np.zeros(n_grp, GRP), np.zeros((n_band, n_grp), TAB)
    for gi in range(n_grp):
        geo, rho, tilt, emin, emax = [], [], [], [], []
        for j, (_, lat, lon, alt) in enumerate(st[gi * NS:(gi + 1) * NS]):
            g, e, n_, u, gc, r, tl = station(lat, lon, alt)
            md = masks[gi * NS + j]; sm = np.sin(np.radians(md))
            grps[gi]['sta'][j] = (g, e, n_, u, sm.min(), sm.max())
            grps[gi]['mask'][j] = sm
            geo.append(gc); rho.append(r); tilt.append(tl)
            emin.append(math.radians(md.min())); emax.append(math.radians(md.max()))
        for b in range(n_band):
            m = band == b
            tabs[b, gi]['in'], tabs[b, gi]['mb'] = tables(*map(np.array, (geo, rho, tilt, emin, emax)),
                                                          lo[m].min(), hi[m].max())
    th, thd = theta_GMST1982(t0.ut1)
    job = np.array([(len(sats), n_grp, n_step, tail, dt_min, n_band, bam(th), bam(thd * dt_min / 1440))], JOB)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name, a in [('job', job), ('sat', recs), ('grp', grps), ('tab', tabs)]: a.tofile(out / f'{name}.bin')
    (out / 'meta.json').write_text(json.dumps(dict(
        t0_utc=list(t0_utc), dt_s=dt_s, n_step=n_step, sat_ids=[i for i, _ in sats], stations=[s[0] for s in st])))
    return job[0]
```

Notes:

- `load_sats` reads OMM JSON and 3LE. Section 10 tells you to download OMM. The 3LE branch stays because the tests of section 0.2 used a 3LE catalog.
- `load_sats` skips an OMM record that python-sgp4 cannot read, and prints the number of skipped records.
- `prep` stops with a message for each of these conditions:
  - no LEO satellites, or no stations
  - a job that is not in the contract limits (section 1.4)
  - an unknown station key in the mask file
  - a mask value that is not 1 number or 360 numbers in [0, 90]

### 6.5 `py/sv/ref.py` (tested)

```python
"""ref: float64 golden passes from the catalog (not from sat.bin). No cell tables, no float32, no windows."""
import json
import numpy as np
from sgp4.api import Satrec, jday
from skyfield.api import load
from skyfield.sgp4lib import theta_GMST1982
from .post import PASS
from .prep import alive, load_masks, load_sats, load_stations, station


def ref(cat, station_files, mask_file, out_dir):
    m = json.loads(open(f'{out_dir}/meta.json').read())
    t0 = load.timescale(builtin=True).utc(*m['t0_utc'])
    jd, fr = jday(*m['t0_utc'])
    dd = np.arange(m['n_step']) * m['dt_s'] / 86400.0
    th = theta_GMST1982(t0.ut1 + dd)[0]; c, s = np.cos(th), np.sin(th)
    fast, slow, st = dict(load_sats(cat, Satrec)), dict(load_sats(cat)), load_stations(station_files)
    sts = [(*station(lat, lon, alt)[:4], np.sin(np.radians(md)))
           for (_, lat, lon, alt), md in zip(st, load_masks(mask_file, st))]
    key, dur = [np.zeros(0, '<u8')], [np.zeros(0, '<u2')]
    for si, sid in enumerate(m['sat_ids']):
        err, r, _ = fast[sid].sgp4_array(np.full(dd.size, jd), fr + dd)
        q = slow[sid]                                           # python-sgp4 has no stop after decay: see alive()
        ok = (err == 0) & alive(q, (jd - q.jdsatepoch + fr - q.jdsatepochF + dd) * 1440)
        r = np.where(ok[:, None], r, 0.0)
        p = np.stack([c * r[:, 0] + s * r[:, 1], -s * r[:, 0] + c * r[:, 1], r[:, 2]], 1)
        for j, (g, e, n, u, sm) in enumerate(sts):
            d = p - g; uu = d @ u; d2 = (d * d).sum(1)
            az = np.degrees(np.arctan2(d @ e, d @ n)) % 360.0
            vis = ok & (uu > 0) & (uu * uu >= sm[np.minimum(az.astype(int), 359)] ** 2 * d2)
            x = np.diff(np.concatenate([[0], vis.view(np.int8), [0]]))
            a, b = np.flatnonzero(x == 1), np.flatnonzero(x == -1)
            key.append((si << 44 | j << 30) + a.astype('<u8')); dur.append((b - a).astype('<u2'))
    x = np.zeros(sum(map(len, key)), PASS); x['key'], x['dur'] = np.concatenate(key), np.concatenate(dur)
    return x                                                    # sorted by key: the loops go up in sat, station, AOS
```

### 6.6 `py/sv/post.py` (tested)

```python
"""post: decode pass.bin, compare two pass sets, write passes.csv."""
import csv
from datetime import datetime, timedelta
import numpy as np

PASS = np.dtype([('key', '<u8'), ('dur', '<u2')])   # key = sat << 44 | station << 30 | AOS step (30 bits)


def blocks(path):
    """pass.bin -> (kbase, sorted records) for each block."""
    with open(path, 'rb') as f:
        while (h := np.fromfile(f, '<u8', 2)).size:
            yield int(h[0]), np.sort(np.fromfile(f, '<u8', int(h[1])))


def decode(path):
    """pass.bin -> PASS array, sorted by key (satellite, station, AOS step)."""
    k, d = [np.zeros(0, '<u8')], [np.zeros(0, '<u2')]
    for kb, r in blocks(path):
        k.append((r >> 30 << 30) | ((r >> 13 & 0x1FFFF) + kb)); d.append((r & 0x1FFF).astype('<u2'))
    x = np.zeros(sum(map(len, k)), PASS); x['key'], x['dur'] = np.concatenate(k), np.concatenate(d)
    return x[np.argsort(x['key'], kind='stable')]


def compare(a, b, tol=1):
    """a, b: sorted PASS arrays. A pass of a has a match if b has a pass of the same satellite and station
    with AOS and LOS within tol steps. ok: >= 99.99 % in both directions, counts within 0.01 %, no duplicates."""
    def pct(x, y):
        if not len(y): return 0.0
        i, hit = np.searchsorted(y['key'], x['key']), np.zeros(len(x), bool)
        for j in (i - 1, i):                                    # the two nearest keys in y
            j = np.clip(j, 0, len(y) - 1); d = (y['key'][j] - x['key']).astype(np.int64)
            hit |= (np.abs(d) <= tol) & (np.abs(d + y['dur'][j] - x['dur'].astype(np.int64)) <= tol)
        return 100.0 * int(hit.sum()) / max(len(x), 1)
    c = dict(n_a=len(a), n_b=len(b), pct_a_in_b=pct(a, b), pct_b_in_a=pct(b, a),
             dup_a=int((np.diff(a['key']) == 0).sum()), dup_b=int((np.diff(b['key']) == 0).sum()))
    c['ok'] = (min(c['pct_a_in_b'], c['pct_b_in_a']) >= 99.99 and abs(len(a) - len(b)) <= 1e-4 * len(b)
               and c['dup_a'] + c['dup_b'] == 0)
    return c


def to_csv(pass_bin, meta, out):
    """Rows: norad_id, station, aos_utc, los_utc, duration_s. AOS = first visible step, LOS = first step after."""
    ids, names, dt = np.array(meta['sat_ids']), np.array(meta['stations']), meta['dt_s']
    t0 = np.datetime64(datetime(*meta['t0_utc'][:5]) + timedelta(seconds=meta['t0_utc'][5]), 'ms')
    utc = lambda k: np.datetime_as_string(t0 + np.round(k * (dt * 1e3)).astype('timedelta64[ms]'))
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['norad_id', 'station', 'aos_utc', 'los_utc', 'duration_s'])
        for kb, b in blocks(pass_bin):
            for r in np.array_split(b, len(b) // 1000000 + 1):  # 1 million rows at a time: the memory use stays small
                k, n = (r >> 13 & 0x1FFFF) + kb, r & 0x1FFF
                w.writerows(zip(ids[r >> 44], names[r >> 30 & 0x3FFF], utc(k), utc(k + n), n * dt))
```

Notes:

- `cmp` uses about 40 B of memory for each pass and each file (measured: 0.7 GB for 2 × 8.47 million passes). Two files of the full job need about 20 GB. If the Mac has less free memory, compare the full job as 15 jobs of 1 day.
- `to_csv` writes about 0.8 million rows each second. The rows are in block order. In each block, they are sorted by satellite index, station, and AOS.

### 6.7 `py/sv/fetch.py` (tested: CelesTrak and station files. Not run: Space-Track, because the Mac has no account)

```python
"""fetch: download the OMM catalog and the station files. Rate rules: docs/PLAN.md section 10.1."""
import os, time, urllib.request, urllib.parse, http.cookiejar
from pathlib import Path

BRAHE = 'https://raw.githubusercontent.com/duncaneddy/brahe/88fc718c409fc424df4218694dab2478f6a39ab0/data/groundstations/'
PROVIDERS = ['atlas', 'aws', 'dsn', 'ksat', 'leaf', 'nen', 'ssc', 'viasat']


def save(out, source, read):
    """Download one catalog with read(). Write it and a sidecar .txt file (source, UTC time)."""
    p = Path(out); p.parent.mkdir(parents=True, exist_ok=True)
    assert not p.exists() or time.time() - p.stat().st_mtime > 7200, f'{p} is less than 2 h old: do not download again'
    data = read()
    assert data.lstrip().startswith(b'[{'), f'{source}: the reply is not an OMM JSON list: {data[:200]!r}'
    p.write_bytes(data); p.with_suffix('.txt').write_text(f'{source} {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}\n')


def celestrak(out):                            # no account. Active satellites, all orbits (16,927 on 2026-12-05)
    url = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json'
    save(out, 'celestrak active', lambda: urllib.request.urlopen(url).read())


def spacetrack(out):                           # account needed. All on-orbit LEO objects (about 29,000)
    q = ('https://www.space-track.org/basicspacedata/query/class/gp/decay_date/null-val/epoch/%3Enow-10/'
         'MEAN_MOTION/%3E11.25/ECCENTRICITY/%3C0.25/format/json')
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    def read():
        r = op.open('https://www.space-track.org/ajaxauth/login', urllib.parse.urlencode(
            {'identity': os.environ['SPACETRACK_USER'], 'password': os.environ['SPACETRACK_PASS']}).encode()).read()
        assert b'Failed' not in r, 'Space-Track login failed: check SPACETRACK_USER and SPACETRACK_PASS'
        return op.open(q).read()
    save(out, 'spacetrack leo', read)


def stations(out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for p in PROVIDERS: urllib.request.urlretrieve(BRAHE + p + '.json', f'{out_dir}/{p}.json')
```

The station files at the fixed Brahe commit are byte-identical to the 8 files that the tests of section 0.2 used.

### 6.8 `py/sv/__main__.py` (tested: prep, ref, csv, cmp, metal)

```python
"""python -m sv fetch|prep|ref|csv|cmp|metal ... Run it in py/. See docs/PLAN.md section 7."""
import argparse, glob, json, sys
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / 'data'
a = argparse.ArgumentParser(prog='sv'); c = a.add_subparsers(dest='cmd', required=True)
f = c.add_parser('fetch'); f.add_argument('--source', choices=['celestrak', 'spacetrack'], default='celestrak')
for name in ('prep', 'ref'):
    p = c.add_parser(name); p.add_argument('--cat', required=True); p.add_argument('--masks')
    p.add_argument('--stations', default=str(DATA / 'groundstations/*.json')); p.add_argument('--out', required=True)
    if name == 'prep':
        p.add_argument('--start', required=True, help='UTC, e.g. 2026-12-06T00:00:00')
        p.add_argument('--days', type=float, required=True); p.add_argument('--step', type=float, default=1.0)
        p.add_argument('--every', type=int, default=1, help='keep only NORAD ids that are multiples of N')
c.add_parser('csv').add_argument('run'); m = c.add_parser('cmp'); m.add_argument('a'); m.add_argument('b')
c.add_parser('metal').add_argument('run')
x = a.parse_args()
if x.cmd == 'fetch':
    from . import fetch
    getattr(fetch, x.source)(DATA / 'catalog.json'); fetch.stations(DATA / 'groundstations')
elif x.cmd == 'prep':
    from .prep import prep
    assert x.every > 0 and x.days > 0 and x.step > 0, '--every, --days, and --step must be > 0'
    t = datetime.fromisoformat(x.start)
    if t.tzinfo: t = t.astimezone(timezone.utc)                   # a time with a UTC offset becomes UTC
    j = prep(x.cat, sorted(glob.glob(x.stations)), x.masks, (t.year, t.month, t.day, t.hour, t.minute,
             t.second + t.microsecond / 1e6), x.days, x.step, x.out, keep=lambda i: i % x.every == 0)
    print({k: j[k].item() for k in ('n_sat', 'n_grp', 'n_step', 'tail', 'n_band')})
elif x.cmd == 'ref':
    import numpy as np
    from .ref import ref
    r = ref(x.cat, sorted(glob.glob(x.stations)), x.masks, x.out); np.save(f'{x.out}/ref.npy', r); print(len(r), 'passes')
elif x.cmd == 'csv':
    from .post import to_csv
    to_csv(f'{x.run}/pass.bin', json.load(open(f'{x.run}/meta.json')), f'{x.run}/passes.csv')
elif x.cmd == 'cmp':
    import numpy as np
    from .post import decode, compare
    r = compare(*(np.load(p) if p.endswith('.npy') else decode(p) for p in (x.a, x.b)))
    print(r); sys.exit(not r['ok'])                               # exit code 1: the pass sets do not agree
elif x.cmd == 'metal':
    from .metal import run
    run(x.run, f'{x.run}/pass_metal.bin')
```

### 6.9 `py/sv/metal.py` (tested on M4 Max)

```python
"""metal: run the input contract on the Apple GPU (MLX). Writes the same pass.bin as svcpu."""
from pathlib import Path
import numpy as np
import mlx.core as mx

SINK = '''
struct AtomSink { device atomic_uint* o; uint cap;
  void push(ulong x) { uint i = atomic_fetch_add_explicit(&o[0], 1u, memory_order_relaxed);
    if (i < cap) { atomic_store_explicit(&o[2 + 2 * i], (uint)x, memory_order_relaxed);
                   atomic_store_explicit(&o[3 + 2 * i], (uint)(x >> 32), memory_order_relaxed); } } };
'''
SRC = '''
  const device Job* jb = (const device Job*)job;
  uint t = thread_position_in_grid.x, g = prm[0], K0 = prm[1], K1 = prm[2], win = prm[3];
  uint s = t % jb->n_sat, k0 = K0 + (t / jb->n_sat) * win;   // neighbour threads: neighbour sats
  if (k0 >= K1) return;
  uint k1 = min(k0 + win, K1), kmax = min(k1 + jb->tail, jb->n_step);
  AtomSink o{out, prm[4]};
  sv_window(jb, (const device Rec*)sat, (const device Grp*)grp, (const device Tab*)tab, s, g, k0, k1, kmax, K0, o);
'''
KERNEL = mx.fast.metal_kernel(name='sv', input_names=['job', 'sat', 'grp', 'tab', 'prm'], output_names=['out'],
                              header=(Path(__file__).parents[2] / 'core/sgp4vis.h').read_text() + SINK,
                              source=SRC, atomic_outputs=True)


def run(d, out, launch=86400, win=3600, cap=1 << 24):
    rd = lambda n: mx.array(np.fromfile(f'{d}/{n}.bin', np.uint32))
    job, sat, grp, tab = rd('job'), rd('sat'), rd('grp'), rd('tab')
    n_sat, n_grp, n_step, n_band = (int(x) for x in np.fromfile(f'{d}/job.bin', np.uint32)[[0, 1, 2, 5]])
    assert (job.size, sat.size, grp.size, tab.size) == (10, 42 * n_sat, 47872 * n_grp, 129600 * n_band * n_grp), \
        'file sizes do not agree with job.bin'
    with open(out, 'wb') as f:
        for g in range(n_grp):
            for K0 in range(0, n_step, launch):
                K1 = min(K0 + launch, n_step)
                while True:
                    o = KERNEL(inputs=[job, sat, grp, tab, mx.array([g, K0, K1, win, cap], mx.uint32)],
                               grid=(n_sat * -(-(K1 - K0) // win), 1, 1), threadgroup=(64, 1, 1),
                               output_shapes=[(2 + 2 * cap,)], output_dtypes=[mx.uint32], init_value=0)[0]
                    n = int(o[0].item())
                    if n <= cap: break
                    cap = n + n // 8                                  # buffer too small: run again
                np.array([K0, n], '<u8').tofile(f)
                np.array(o[2:2 + 2 * n]).view('<u8').tofile(f)
```

`run` stops with the message `file sizes do not agree with job.bin` if an input file has an incorrect size (tested with a `sat.bin` that is 168 B too short).

### 6.10 `rust/Cargo.toml`, `rust/build.rs`, `rust/src/main.rs` (tested)

```toml
[package]
name = "svcpu"
version = "0.1.0"
edition = "2021"

[dependencies]
rayon = "1"

[build-dependencies]
cc = "1"

[profile.release]
lto = true
codegen-units = 1
```

```rust
fn main() {
    println!("cargo:rerun-if-changed=../core");
    cc::Build::new().cpp(true).std("c++17").opt_level(3)
        .file("../core/cpu.cpp").compile("sgp4vis");
}
```

```rust
//! svcpu IN_DIR OUT_FILE [LAUNCH_STEPS] : runs the input contract on all CPU cores and writes pass.bin.
use rayon::prelude::*;
use std::io::Write;

#[repr(C)]
struct Job { n_sat: u32, n_grp: u32, n_step: u32, tail: u32, dt_min: f32, n_band: u32, gmst0: u64, dgmst: u64 }
extern "C" {
    fn sv_cpu(jb: *const Job, sat: *const u64, grp: *const u64, tab: *const u64, s: u32, g: u32, k0: u32, k1: u32,
              out: *mut u64, cap: usize) -> usize;
}

fn read_u64(path: String) -> Vec<u64> { // u64 storage keeps the C++ structs 8-byte aligned
    let b = std::fs::read(&path).expect(&path);
    b.chunks(8).map(|c| { let mut a = [0u8; 8]; a[..c.len()].copy_from_slice(c); u64::from_le_bytes(a) }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 3, "usage: svcpu IN_DIR OUT_FILE [LAUNCH_STEPS]");
    let launch: u32 = a.get(3).map_or(86_400, |x| x.parse().unwrap()); // steps per launch block
    assert!((1..=131_072).contains(&launch), "LAUNCH_STEPS must be 1..131072 (the AOS offset has 17 bits)");
    let rd = |n: &str| read_u64(format!("{}/{}", a[1], n));
    let (jb, sat, grp, tab) = (rd("job.bin"), rd("sat.bin"), rd("grp.bin"), rd("tab.bin"));
    assert!(jb.len() == 5, "job.bin must be 40 B");
    let job = unsafe { &*(jb.as_ptr() as *const Job) };
    let (ns, ng, nb) = (job.n_sat as usize, job.n_grp as usize, job.n_band as usize);
    assert!(sat.len() == 21 * ns && grp.len() == 23_936 * ng && tab.len() == 64_800 * nb * ng, "file sizes do not agree with job.bin");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).expect(&a[2]));
    for g in 0..job.n_grp {
        for k0 in (0..job.n_step).step_by(launch as usize) {
            let k1 = (k0 + launch).min(job.n_step);
            let recs: Vec<u64> = (0..job.n_sat).into_par_iter().flat_map_iter(|s| {
                let mut v = vec![0u64; 4096];
                loop {
                    let n = unsafe { sv_cpu(job, sat.as_ptr(), grp.as_ptr(), tab.as_ptr(), s, g, k0, k1, v.as_mut_ptr(), v.len()) };
                    if n <= v.len() { v.truncate(n); return v; }
                    v.resize(n, 0);
                }
            }).collect();
            for x in [k0 as u64, recs.len() as u64].iter().chain(&recs) { f.write_all(&x.to_le_bytes()).unwrap(); }
        }
    }
}
```

### 6.11 `cuda/svcuda.cu` and `cuda/build.bat` (not compiled. Syntax check of `svcuda.cu` only: clang in CUDA mode with a mock header)

```cpp
// svcuda.cu - run the input contract on an NVIDIA GPU. Writes the same pass.bin as svcpu.
// Build on Windows: build.bat (vcvars64.bat, then nvcc -O3 -std=c++17 -arch=sm_86 -o svcuda.exe svcuda.cu)
// Run: svcuda IN_DIR OUT_FILE [LAUNCH_STEPS]
#include "../core/sgp4vis.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); exit(1); } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) DIE("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); } while (0)

struct AtomSink { u64* o; u32* n; u32 cap;
  __device__ void push(u64 x) { u32 i = atomicAdd(n, 1u); if (i < cap) o[i] = x; } };

__global__ void sv_kernel(const Job* jb, const Rec* sat, const Grp* grp, const Tab* tab, u32 g, u32 K0, u32 K1,
                          u32 win, u64* o, u32* n, u32 cap) {
  u32 t = blockIdx.x * blockDim.x + threadIdx.x, s = t % jb->n_sat, k0 = K0 + (t / jb->n_sat) * win;
  if (k0 >= K1) return;                               // neighbour threads = neighbour sats (same band)
  u32 k1 = min(k0 + win, K1), kmax = min(k1 + jb->tail, jb->n_step);
  AtomSink sk{o, n, cap};
  sv_window(jb, sat, grp, tab, s, g, k0, k1, kmax, K0, sk);
}

template <class T> std::vector<T> rd(const char* d, const char* name) {
  char p[1024]; snprintf(p, sizeof p, "%s/%s", d, name); FILE* f = fopen(p, "rb");
  if (!f) DIE("cannot open %s\n", p);
  fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
  if (z % sizeof(T)) DIE("%s: the size is not a multiple of %d B\n", p, (int)sizeof(T));
  std::vector<T> v(z / sizeof(T)); fread(v.data(), sizeof(T), v.size(), f); fclose(f); return v;
}
template <class T> T* up(const std::vector<T>& v) {
  T* p; CK(cudaMalloc((void**)&p, v.size() * sizeof(T)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}

int main(int argc, char** argv) {
  if (argc < 3) DIE("usage: svcuda IN_DIR OUT_FILE [LAUNCH_STEPS]\n");
  const u32 LAUNCH = argc > 3 ? atoi(argv[3]) : 86400, WIN = 3600;   // a launch must be shorter than the Windows TDR limit (2 s)
  auto job = rd<Job>(argv[1], "job.bin"); auto sat = rd<Rec>(argv[1], "sat.bin");
  auto grp = rd<Grp>(argv[1], "grp.bin"); auto tab = rd<Tab>(argv[1], "tab.bin"); FILE* f = fopen(argv[2], "wb");
  if (!f || LAUNCH < 1 || LAUNCH > 131072) DIE("cannot open %s, or LAUNCH_STEPS is not 1..131072\n", argv[2]);
  if (job.size() != 1 || sat.size() != job[0].n_sat || grp.size() != job[0].n_grp ||
      tab.size() != (size_t)job[0].n_band * job[0].n_grp) DIE("the file sizes do not agree with job.bin\n");
  const Job& J = job[0]; Job* dj = up(job); Rec* ds = up(sat); Grp* dg = up(grp); Tab* dt = up(tab);
  u32 cap = 1u << 24, n = 0, *dn; u64* dout;
  CK(cudaMalloc((void**)&dn, 4)); CK(cudaMalloc((void**)&dout, cap * 8ull));
  std::vector<u64> h;
  for (u32 g = 0; g < J.n_grp; g++)
    for (u32 K0 = 0; K0 < J.n_step; K0 += LAUNCH) {
      u32 K1 = std::min(K0 + LAUNCH, J.n_step), nt = J.n_sat * ((K1 - K0 + WIN - 1) / WIN);
      for (;;) {
        CK(cudaMemset(dn, 0, 4));
        sv_kernel<<<(nt + 127) / 128, 128>>>(dj, ds, dg, dt, g, K0, K1, WIN, dout, dn, cap);
        CK(cudaGetLastError()); CK(cudaMemcpy(&n, dn, 4, cudaMemcpyDeviceToHost));
        if (n <= cap) break;
        CK(cudaFree(dout)); cap = n + n / 8; CK(cudaMalloc((void**)&dout, cap * 8ull));   // buffer too small: run again
      }
      h.resize(n); CK(cudaMemcpy(h.data(), dout, n * 8ull, cudaMemcpyDeviceToHost));
      u64 hd[2] = {K0, n}; fwrite(hd, 8, 2, f); fwrite(h.data(), 8, n, f);
    }
  fclose(f);
}
```

```bat
@echo off
rem build.bat - compiles svcuda.exe next to this file. Run it in cmd or through ssh.
rem If Visual Studio is in a different folder, change the vcvars64.bat path.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
nvcc -O3 -std=c++17 -arch=sm_86 -o "%~dp0svcuda.exe" "%~dp0svcuda.cu"
```

### 6.12 `fpga/hls/sv_hls.cpp` (C simulation on the Mac only, not synthesized)

```cpp
// sv_hls.cpp - ZCU104 PL kernel (Vitis HLS). One call: sats [s0, s1) of ONE band, station group g,
// launch [K0, K1). It writes the same u64 pass records as sv_window in sgp4vis.h, in another order.
// The ports are raw words of the contract files: job.bin and sat.bin as u64, grp.bin and tab.bin as u32.
#include "../../core/sgp4vis.h"
#include <hls_stream.h>
#define B 16                           // sats in flight; must be more than the latency of stage bits
#define NC (SV_NB * SV_NL)             // cells in one table
#define LAST 0xFFFFFFFFFFFFFFFFull     // end token of the record stream (sat index 2^20-1 is reserved)

struct Item { float p[3]; u32 sure[SV_W], mb[SV_W], i, k, n; bool last; };   // one (sat, step) + table row; n = maybe count
struct Tok { u32 sure[SV_W], i, k, j; bool v, first, end, last; };       // one maybe test, or one empty item
struct Edge { u32 up[SV_W], dn[SV_W], i, k; bool last; };                // visibility change

static float f32(u32 u) { union { u32 u; float f; } c; c.u = u; return c.f; }   // raw bits -> float

static void pos(const Rec* rb, const Job* jb, const u32 tin[NC][SV_W], const u32 tmb[NC][SV_W], u32 nb,
                u32 ka, u32 kmax, hls::stream<Item>& out) {
  for (u32 k = ka; k <= kmax; k++)
    for (u32 i = 0; i < B; i++) {
#pragma HLS PIPELINE II=2
      Item it; u32 cell = 0; it.i = i; it.k = k; it.last = false;   // k == kmax: all off => owned passes close
      bool ok = i < nb && k < kmax && sv_itrs(&rb[i], k, jb, it.p, &cell);
      it.n = 0u;
      for (int w = 0; w < SV_W; w++) {
        it.sure[w] = ok ? tin[cell][w] : 0u; it.mb[w] = ok ? tmb[cell][w] : 0u;
        for (int b = 0; b < 32; b++) it.n += it.mb[w] >> b & 1u;
      }
      out.write(it);
    }
  Item e; e.last = true; out.write(e);
}

static void scan(const Sta* sta, const float mask[SV_NS][360], hls::stream<Item>& in, hls::stream<Tok>& out) {
  Item it; u32 m[SV_W] = {0u, 0u, 0u, 0u}, left = 0u;
  for (bool more = false;;) {                                   // one cycle per maybe test, or per empty item
#pragma HLS PIPELINE II=1
    bool first = !more;
    if (first) {
      it = in.read();
      if (it.last) { Tok t; t.last = true; out.write(t); break; }
      for (int w = 0; w < SV_W; w++) m[w] = it.mb[w];
      left = it.n;
    }
    int w = m[0] ? 0 : (m[1] ? 1 : (m[2] ? 2 : 3));
    Tok t; t.i = it.i; t.k = it.k; t.first = first; t.last = false; t.j = m[w] ? w * 32 + SV_CTZ(m[w]) : 0u;
    for (int x = 0; x < SV_W; x++) t.sure[x] = it.sure[x];
    t.v = m[w] != 0u && sv_test(&sta[t.j], mask[t.j], it.p);
    bool z0 = m[0] == 0u, z1 = z0 && m[1] == 0u, z2 = z1 && m[2] == 0u;   // clear the lowest set bit of m: a short path
    m[0] &= m[0] - 1u; if (z0) m[1] &= m[1] - 1u; if (z1) m[2] &= m[2] - 1u; if (z2) m[3] &= m[3] - 1u;
    more = left > 1u; left = left ? left - 1u : 0u; t.end = !more;        // the loop decision uses only the counter
    out.write(t);
  }
}

static void bits(hls::stream<Tok>& in, hls::stream<Edge>& es) {
  u32 prev[B][SV_W], cur[SV_W];
#pragma HLS ARRAY_PARTITION variable=prev type=complete dim=2
  for (int i = 0; i < B; i++) for (int w = 0; w < SV_W; w++) prev[i][w] = 0u;
  for (;;) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=prev type=inter dependent=false
    Tok t = in.read();
    if (t.last) { Edge e; e.last = true; es.write(e); break; }
    for (int w = 0; w < SV_W; w++)
      cur[w] = (t.first ? t.sure[w] : cur[w]) | (t.v && (int)(t.j >> 5) == w ? 1u << (t.j & 31) : 0u);
    if (t.end) {
      Edge e; u32 any = 0u; e.i = t.i; e.k = t.k; e.last = false;
      for (int w = 0; w < SV_W; w++) {
        e.up[w] = cur[w] & ~prev[t.i][w]; e.dn[w] = prev[t.i][w] & ~cur[w];
        any |= e.up[w] | e.dn[w]; prev[t.i][w] = cur[w];
      }
      if (any) es.write(e);
    }
  }
}

static void edge(u32 s, u32 g, u32 K0, u32 K1, hls::stream<Edge>& es, hls::stream<u64>& out) {
  u32 own[B][SV_W], aos[B][SV_NS];                               // same rules as sv_window
  for (int i = 0; i < B; i++) for (int w = 0; w < SV_W; w++) own[i][w] = 0u;
  for (;;) {
    Edge e = es.read();
    if (e.last) break;
    for (int w = 0; w < SV_W; w++) {
      u32 up = (e.k >= K0 && e.k < K1) ? e.up[w] : 0u, dn = e.dn[w] & own[e.i][w];
      for (u32 m = up; m != 0u; m &= m - 1u) aos[e.i][w * 32 + SV_CTZ(m)] = e.k;
      for (u32 m = dn; m != 0u; m &= m - 1u) {
        u32 j = w * 32 + SV_CTZ(m);
        out.write(sv_rec(s + e.i, g * SV_NS + j, aos[e.i][j] - K0, e.k - aos[e.i][j]));
      }
      own[e.i][w] = (own[e.i][w] | up) & ~dn;
    }
  }
  out.write(LAST);
}

static void store(hls::stream<u64>& in, u64* out, u32 cap, u32* n) {
  for (u32 c = *n;;) {
#pragma HLS PIPELINE II=1
    u64 x = in.read();
    if (x == LAST) { *n = c; break; }
    if (c < cap) out[c] = x;
    c++;
  }
}

static void batch(const Rec* rb, const Job* jb, const Sta* sta, const float mask[SV_NS][360],
                  const u32 tin[NC][SV_W], const u32 tmb[NC][SV_W], u32 nb, u32 s, u32 g, u32 K0, u32 K1,
                  u32 ka, u32 kmax, u64* out, u32 cap, u32* n) {
#pragma HLS DATAFLOW
  hls::stream<Item> a("a"); hls::stream<Tok> t("t"); hls::stream<Edge> e("e"); hls::stream<u64> o("o");
#pragma HLS STREAM variable=a depth=16
#pragma HLS STREAM variable=e depth=64
  pos(rb, jb, tin, tmb, nb, ka, kmax, a);                         // linear chain: no fork, no join
  scan(sta, mask, a, t);
  bits(t, e);
  edge(s, g, K0, K1, e, o);
  store(o, out, cap, n);
}

// Precondition: all sats in [s0, s1) have the same band (sat.bin is sorted by band).
// Argument names are lower case and not HDL keywords, so the register names stay the same in PYNQ.
// The depth values are for co-simulation only: a job with 1 group, 1 band, and not more than 64 sats.
extern "C" void sv_hls(const u64* job, const u64* sat, const u32* grp, const u32* tab, u32 s0, u32 s1,
                       u32 g, u32 k0, u32 k1, u64* recs, u32 cap, u32* n_out) {
#pragma HLS INTERFACE m_axi port=job offset=slave bundle=gmem0 depth=5
#pragma HLS INTERFACE m_axi port=sat offset=slave bundle=gmem0 depth=1344
#pragma HLS INTERFACE m_axi port=recs offset=slave bundle=gmem0 depth=65536
#pragma HLS INTERFACE m_axi port=grp offset=slave bundle=gmem1 depth=47872
#pragma HLS INTERFACE m_axi port=tab offset=slave bundle=gmem1 depth=129600
#pragma HLS INTERFACE s_axilite port=s0
#pragma HLS INTERFACE s_axilite port=s1
#pragma HLS INTERFACE s_axilite port=g
#pragma HLS INTERFACE s_axilite port=k0
#pragma HLS INTERFACE s_axilite port=k1
#pragma HLS INTERFACE s_axilite port=cap
#pragma HLS INTERFACE s_axilite port=n_out
#pragma HLS INTERFACE s_axilite port=return
  static Job jb; static Rec rb[B]; static Sta sta[SV_NS]; static float mask[SV_NS][360];
  u32 tin[NC][SV_W], tmb[NC][SV_W];    // 2 x 16,200 x 128 bit -> 16 URAM. Not static: a URAM cannot have start values
#pragma HLS AGGREGATE variable=rb
#pragma HLS BIND_STORAGE variable=rb type=ram_1p impl=lutram
#pragma HLS AGGREGATE variable=sta
#pragma HLS ARRAY_RESHAPE variable=tin type=complete dim=2
#pragma HLS ARRAY_RESHAPE variable=tmb type=complete dim=2
#pragma HLS BIND_STORAGE variable=tin type=ram_1p impl=uram
#pragma HLS BIND_STORAGE variable=tmb type=ram_1p impl=uram
  u64 j0 = job[0], j1 = job[1], j2 = job[2];
  jb.n_sat = (u32)j0; jb.n_grp = (u32)(j0 >> 32); jb.n_step = (u32)j1; jb.tail = (u32)(j1 >> 32);
  jb.dt_min = f32((u32)j2); jb.n_band = (u32)(j2 >> 32); jb.gmst0 = job[3]; jb.dgmst = job[4];
  const u32* gw = grp + g * (SV_NS * 374);                      // Grp: 128 x 14 words Sta, 128 x 360 words mask
  for (u32 j = 0; j < SV_NS; j++) {
    float v[14]; Sta t;
    for (u32 x = 0; x < 14; x++) v[x] = f32(gw[j * 14 + x]);
    for (u32 x = 0; x < 3; x++) { t.g[x] = v[x]; t.e[x] = v[3 + x]; t.n[x] = v[6 + x]; t.u[x] = v[9 + x]; }
    t.smin = v[12]; t.smax = v[13]; sta[j] = t;
  }
  for (u32 j = 0; j < SV_NS; j++)
    for (u32 x = 0; x < 360; x++) mask[j][x] = f32(gw[SV_NS * 14 + j * 360 + x]);
  const u32* tw = tab + ((u32)sat[s0 * 21 + 20] * jb.n_grp + g) * (2 * NC * SV_W);   // Rec.band: word 20 of 21
  for (u32 c = 0; c < 2 * NC; c++) {                            // Tab: NC rows of sure bits, NC rows of maybe bits
#pragma HLS PIPELINE
    for (u32 w = 0; w < SV_W; w++) { u32 v = tw[c * SV_W + w]; if (c < NC) tin[c][w] = v; else tmb[c - NC][w] = v; }
  }
  u32 kmax = k1 + jb.tail < jb.n_step ? k1 + jb.tail : jb.n_step, ka = k0 ? k0 - 1u : 0u, n = 0;
  for (u32 s = s0; s < s1; s += B) {
    u32 nb = s1 - s < B ? s1 - s : B;
    for (u32 i = 0; i < nb; i++) {
      const u64* q = sat + (s + i) * 21; Rec r;
      for (u32 x = 0; x < 3; x++) { r.a0[x] = q[x]; r.da[x] = q[3 + x]; }
      for (u32 x = 0; x < NF / 2; x++) { u64 v = q[6 + x]; r.f[2 * x] = f32((u32)v); r.f[2 * x + 1] = f32((u32)(v >> 32)); }
      r.band = (u32)q[20]; r.pad = 0u; rb[i] = r;
    }
    batch(rb, &jb, sta, mask, tin, tmb, nb, s, g, k0, k1, ka, kmax, recs, cap, &n);
  }
  *n_out = n;
}
```

Kernel structure:

```text
 load (one time for each call): job (5 words), Sta[128], mask[128][360] → BRAM, tin + tmb → URAM
 for each batch of B = 16 satellites: 16 Rec → LUT RAM, then                      DATAFLOW
   pos ──Item──► scan ──Tok──► bits ──Edge──► edge ──u64──► store → DDR
   II=2          II=1          II=1          (1 in 92 items)  II=1
   SGP4 + table  1 mask test   OR of bits,   AOS, ownership,
   row read      per cycle     edge detect   record
```

- The chain is linear. No stream forks and no streams join. Thus a stalled stage cannot make a deadlock.
- `pos` makes one item for each (satellite, step). It does not depend on earlier steps. It reads the two table rows of the cell and puts them in the item.
- `scan` uses max(1, maybe count) cycles for each item. `pos` at II = 2 gives at most one item each 2 cycles. A FIFO of 16 items between `pos` and `scan` holds the items of a burst. The cycle model of section 11.1 gives 2.79 cycles for each item.
- The loop of `scan` must have II = 1, and its loop-carried path must be short. Thus `pos` counts the maybe bits of each item (`n`). `scan` decides with a counter (`left`), not with an OR of the 128 mask bits. `scan` clears the lowest set bit of the 4 words with 3 flags ("all lower words are zero"). An earlier listing used the OR and a word select in this path. An estimate for that path was about 5 ns, which gives II = 2 at 250 MHz.
- `bits` sends an `Edge` only when a visibility bit of the satellite changes. `edge` applies the ownership rules of section 3.7.6.
- The top function copies the inputs from the AXI4 master ports into local arrays, one word at a time. A union changes raw bits to `float`. Vitis HLS cannot copy the large contract structs as one object.
- `tin` and `tmb` have one 128-bit row for each cell (`ARRAY_RESHAPE`). Each uses 8 URAM blocks. They are local arrays, not `static`: a URAM cannot have start values, and each call loads the two tables before it uses them.
- `rb` and `sta` are `AGGREGATE` arrays: one read gives a full record. `rb` (16 records) uses LUT RAM.
- In `bits`, `prev` is divided into 4 arrays (one for each word), thus one cycle can read and write all 4 words of a satellite.
- The `depth` values are only for co-simulation. They are the largest element counts of the co-simulation job (section 7.1).
- Scale with lanes: put 2 or 3 `sv_hls` instances in the block design (`bd.tcl` argument N). The host gives each idle lane the next call.

### 6.13 `fpga/hls/tb.cpp` and `fpga/hls/mock/hls_stream.h` (tested on the Mac)

```cpp
// tb.cpp - C simulation test bench: runs sv_hls on a job directory and writes pass.bin (same format as svcpu).
#include "../../core/sgp4vis.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" void sv_hls(const u64*, const u64*, const u32*, const u32*, u32, u32, u32, u32, u32, u64*, u32, u32*);
template <class T> std::vector<T> rd(const char* d, const char* n, size_t min) {   // min: the m_axi depth for co-simulation
  char p[1024]; snprintf(p, sizeof p, "%s/%s", d, n); FILE* f = fopen(p, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(1); }
  fseek(f, 0, SEEK_END); size_t z = ftell(f) / sizeof(T); fseek(f, 0, SEEK_SET);
  std::vector<T> v(z > min ? z : min); fread(v.data(), sizeof(T), z, f); fclose(f); return v; }
int main(int argc, char** argv) {   // tb IN_DIR OUT_FILE [LAUNCH_STEPS]
  auto job = rd<u64>(argv[1], "job.bin", 5); auto sat = rd<u64>(argv[1], "sat.bin", 1344);
  auto grp = rd<u32>(argv[1], "grp.bin", 47872); auto tab = rd<u32>(argv[1], "tab.bin", 129600);
  u32 n_sat = (u32)job[0], n_grp = (u32)(job[0] >> 32), n_step = (u32)job[1], L = argc > 3 ? atoi(argv[3]) : 86400;
  u32 cap = 1u << 24; std::vector<u64> out(cap); FILE* f = fopen(argv[2], "wb");
  for (u32 g = 0; g < n_grp; g++)
    for (u32 K0 = 0; K0 < n_step; K0 += L) {
      u32 K1 = K0 + L < n_step ? K0 + L : n_step;
      for (u32 s0 = 0, s1; s0 < n_sat; s0 = s1) {              // one call per band (Rec.band: word 20 of 21)
        for (s1 = s0 + 1; s1 < n_sat && (u32)sat[s1 * 21 + 20] == (u32)sat[s0 * 21 + 20]; s1++) {}
        u32 n = 0; sv_hls(job.data(), sat.data(), grp.data(), tab.data(), s0, s1, g, K0, K1, out.data(), cap, &n);
        if (n > cap) { fprintf(stderr, "%u passes > cap %u\n", n, cap); return 1; }
        u64 hd[2] = {K0, n}; fwrite(hd, 8, 2, f); fwrite(out.data(), 8, n, f);
      }
    }
  fclose(f);
}
```

```cpp
// Mac-only stand-in for Vitis HLS hls_stream.h (C simulation semantics: unbounded FIFO).
#pragma once
#include <deque>
namespace hls { template <class T> class stream { std::deque<T> q; public:
  stream() {} stream(const char*) {} void write(const T& x) { q.push_back(x); }
  T read() { T x = q.front(); q.pop_front(); return x; } bool empty() const { return q.empty(); } }; }
```

### 6.14 `fpga/hls/run_hls.tcl` and `fpga/vivado/bd.tcl` (not run)

```tcl
# run_hls.tcl - Vitis HLS 2024.1. Run in fpga/hls:  vitis-run --mode hls --tcl run_hls.tcl
# Before you start: copy the co-simulation job folder (plan section 9.3, step 1) to fpga/hls/job.
open_project -reset sv_prj
set_top sv_hls
add_files sv_hls.cpp -cflags "-std=c++14"
add_files -tb tb.cpp -cflags "-std=c++14"
open_solution -reset sol -flow_target vivado
set_part xczu7ev-ffvc1156-2-e
create_clock -period 4.0 -name default            ;# 250 MHz
csim_design -argv "[pwd]/job [pwd]/job/pass_csim.bin 200"
csynth_design
cosim_design -argv "[pwd]/job [pwd]/job/pass_cosim.bin 200"
export_design -format ip_catalog                  ;# the IP goes to sv_prj/sol/impl/ip
exit
```

```tcl
# bd.tcl - Vivado 2024.1 block design: Zynq MPSoC + N x sv_hls, bitstream, hwh.
# Run in fpga/vivado:  vivado -mode batch -source bd.tcl -tclargs N MHZ     (defaults: N = 1 lane, MHZ = 250)
set n [expr {[llength $argv] > 0 ? [lindex $argv 0] : 1}]
set mhz [expr {[llength $argv] > 1 ? [lindex $argv 1] : 250}]
create_project -force sv ./sv -part xczu7ev-ffvc1156-2-e
set_property board_part xilinx.com:zcu104:part0:1.1 [current_project]
set_property ip_repo_paths [file normalize ../hls/sv_prj/sol/impl/ip] [current_project]
update_ip_catalog
create_bd_design sv
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset 1} $ps
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $mhz] $ps        ;# HPM1 off, HP0 and HP1 on, PL clock
foreach {name si mi} [list ctl 1 $n m0 $n 1 m1 $n 1] {         ;# control fan-out, 2 memory fan-ins
  set_property -dict [list CONFIG.NUM_SI $si CONFIG.NUM_MI $mi] [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect $name]
}
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst
connect_bd_intf_net [get_bd_intf_pins $ps/M_AXI_HPM0_FPD] [get_bd_intf_pins ctl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins m0/M00_AXI] [get_bd_intf_pins $ps/S_AXI_HP0_FPD]
connect_bd_intf_net [get_bd_intf_pins m1/M00_AXI] [get_bd_intf_pins $ps/S_AXI_HP1_FPD]
for {set i 0} {$i < $n} {incr i} {
  set ip [create_bd_cell -type ip -vlnv xilinx.com:hls:sv_hls:1.0 sv_hls_$i]
  set k [format %02d $i]
  connect_bd_intf_net [get_bd_intf_pins ctl/M${k}_AXI] [get_bd_intf_pins $ip/s_axi_control]
  connect_bd_intf_net [get_bd_intf_pins $ip/m_axi_gmem0] [get_bd_intf_pins m0/S${k}_AXI]
  connect_bd_intf_net [get_bd_intf_pins $ip/m_axi_gmem1] [get_bd_intf_pins m1/S${k}_AXI]
}
connect_bd_net [get_bd_pins $ps/pl_clk0] [get_bd_pins -hierarchical -filter {TYPE == clk && DIR == I}]
connect_bd_net [get_bd_pins $ps/pl_resetn0] [get_bd_pins rst/ext_reset_in]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins -hierarchical -filter {NAME == aresetn || NAME == ap_rst_n}]
assign_bd_address
validate_bd_design
make_wrapper -files [get_files sv.bd] -top -import
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
open_run impl_1
report_timing_summary -file timing.rpt
report_utilization -file utilization.rpt
if {[get_property STATS.WNS [get_runs impl_1]] < 0} { error "timing is not met at $mhz MHz: see timing.rpt" }
file copy -force ./sv/sv.runs/impl_1/sv_wrapper.bit ./sv.bit
file copy -force ./sv/sv.gen/sources_1/bd/sv/hw_handoff/sv.hwh ./sv.hwh
```

Notes:

- `bd.tcl` makes all connections with explicit commands. It does not use the AXI connection automation, because the automation options change between Vivado versions.
- One `smartconnect` (`ctl`) connects the PS master port to the control ports of the N lanes. Two more (`m0`, `m1`) connect the memory ports of the lanes to the PS ports HP0 and HP1.
- One command connects `pl_clk0` to every clock input of the design. Thus no enabled PS port has an open clock.

### 6.15 `fpga/pynq/svfpga.py` (not run)

```python
"""svfpga: run the input contract on the ZCU104 PL with PYNQ. Writes the same pass.bin as svcpu.
Run as root in the PYNQ venv: python3 svfpga.py IN_DIR OUT_FILE   (OUT_FILE = /dev/null gives the compute time)"""
import sys, time
import numpy as np
from pynq import Overlay, allocate


def run(d, out, bit='sv.bit', launch=86400, chunk=1024, cap=1 << 21):
    ol = Overlay(bit)                                         # sv.hwh must be next to sv.bit
    lanes = [getattr(ol, k) for k in sorted(ol.ip_dict) if k.startswith('sv_hls')]
    def put(ip, name, v):                                     # a 64-bit buffer address uses two registers: _1 low, _2 high
        if hasattr(v, 'device_address'):
            setattr(ip.register_map, name + '_1', v.device_address & 0xFFFFFFFF)
            setattr(ip.register_map, name + '_2', v.device_address >> 32)
        else: setattr(ip.register_map, name, int(v))
    raw = {k: np.fromfile(f'{d}/{k}.bin', np.uint8) for k in ('job', 'sat', 'grp', 'tab')}
    for k, a in raw.items():
        b = allocate(a.shape, np.uint8); b[:] = a; b.sync_to_device(); raw[k] = b
    recs = [allocate((cap,), np.uint64) for _ in lanes]       # one output buffer for each lane
    for ip, r in zip(lanes, recs):
        for k, v in dict(raw, recs=r, cap=cap).items(): put(ip, k, v)
    n_sat, n_grp, n_step = (int(x) for x in raw['job'].view(np.uint32)[:3])
    band = raw['sat'].view(np.uint32).reshape(n_sat, 42)[:, 40]     # Rec.band: word 40 of 42
    cuts = np.flatnonzero(np.diff(band)) + 1
    calls = [dict(s0=s0, s1=min(s0 + chunk, b), g=g, k0=k0, k1=min(k0 + launch, n_step))
             for g in range(n_grp) for k0 in range(0, n_step, launch)                # one call: one launch block and
             for a, b in zip(np.r_[0, cuts], np.r_[cuts, n_sat]) for s0 in range(a, b, chunk)]   # <= chunk sats of one band
    busy, t0 = [None] * len(lanes), time.time()               # the call that each lane does
    with open(out, 'wb') as f:
        while calls or any(busy):
            for i, ip in enumerate(lanes):                    # control register 0: bit 0 = ap_start, bit 2 = ap_idle
                if not ip.read(0) & 4: continue               # this lane is not idle
                if busy[i]:                                   # the call is done: write its block
                    n = int(ip.register_map.n_out)
                    if n > cap: raise RuntimeError(f'{n} passes > cap {cap}: use a larger cap or a smaller chunk')
                    recs[i].sync_from_device()
                    np.array([busy[i]['k0'], n], '<u8').tofile(f); np.asarray(recs[i][:n]).tofile(f)
                busy[i] = calls.pop() if calls else None      # any idle lane takes the next call
                if busy[i]:
                    for k, v in busy[i].items(): put(ip, k, v)
                    ip.write(0, 1)
                    while ip.read(0) & 4: pass                # wait until the call has started
    print(f'{len(lanes)} lanes, {time.time() - t0:.1f} s')


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
```

Notes:

- One call is one launch block and not more than 1,024 satellites of one band. For the 1-day job, the largest call writes 586,311 passes. The default `cap` is 2^21 records (16 MiB for each lane).
- The host starts a call on any idle lane. It reads the control register at offset 0: bit 0 is `ap_start`, bit 2 is `ap_idle`. After it sets `ap_start`, it waits until `ap_idle` is 0. Thus the next poll cannot read the idle state from before the start. It does not use `ap_done`, because the clear behavior of `ap_done` is different between HLS versions.
- The contiguous memory (CMA) must hold the inputs (40 MB to 60 MB for the full job, an estimate) and 16 MiB for each lane. The PYNQ v3.1 device tree sets 512 MiB. Check on the board: `grep -i cma /proc/meminfo`.

### 6.16 Tests: `py/tests/*.py` (tested)

```python
import ctypes, glob, os, subprocess
from datetime import timedelta
from pathlib import Path
import pytest
from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime
from sv.prep import load_sats

ROOT = Path(__file__).resolve().parents[2]
(ROOT / 'runs').mkdir(exist_ok=True)                                     # for --basetemp in pyproject.toml
CAT = os.environ.get('SV_CAT', str(ROOT / 'data/catalog.json'))          # OMM JSON or 3LE
STATIONS = sorted(glob.glob(str(ROOT / 'data/groundstations/*.json')))
_e = sorted(sat_epoch_datetime(s) for _, s in load_sats(CAT, Satrec))
_d = _e[len(_e) // 2].date() + timedelta(days=2)
T0 = (_d.year, _d.month, _d.day, 0, 0, 0)        # test job start: 00:00 UTC, 2 days after the median epoch


@pytest.fixture(scope='session')
def lib(tmp_path_factory):        # core/cpu.cpp as a shared library, for direct calls from Python
    so = tmp_path_factory.mktemp('lib') / 'libsv.so'
    subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', str(ROOT / 'core/cpu.cpp'), '-o', str(so)], check=True)
    return ctypes.CDLL(str(so))
```

```python
"""Core and host checks without a backend: float32 position error, radius bounds, catalog formats."""
import ctypes, json
import numpy as np
from sgp4 import exporter
from sgp4.api import Satrec, jday
from sv.prep import REC, alive, bounds, is_leo, load_sats, pack
from conftest import CAT, T0

JD, FR = jday(*T0)


def leo():   # (pure-Python Satrec for the host, C++ Satrec for the float64 reference) for each LEO record
    return [(m, c) for (_, m), (_, c) in zip(load_sats(CAT), load_sats(CAT, Satrec)) if is_leo(m)]


def age(m, days=0.0):   # minutes from the epoch of m to the job start + days
    return ((JD - m.jdsatepoch) + (FR - m.jdsatepochF) + days) * 1440


def test_position_error(lib):   # float32 core vs float64 python-sgp4 over 15 days
    dt, pairs = 1 / 60.0, leo()
    err, p = [], (ctypes.c_float * 3)()
    for m, c in pairs[::50] + [x for x in pairs if x[0].isimp][:1]:         # + one isimp record (short drag model)
        r = np.zeros(1, REC); r[0] = (*pack(m, age(m), dt), 0, 0)
        for k in range(0, 15 * 86400, 86400 // 8):
            e = lib.sv_pos_c(r.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint32(k), ctypes.c_float(dt), p)
            e64, p64, _ = c.sgp4(JD, FR + k / 86400)
            if not alive(m, age(m, k / 86400)): e64 = 2                     # the core rule for error 2
            assert (e == 0) == (e64 == 0)
            if e == 0: err.append(np.linalg.norm(np.array(p64) - np.array(p[:])))
    err = np.array(err)
    assert len(err) > 1000 and np.median(err) < 0.01 and err.max() < 0.2      # km


def test_radius_bounds():   # prep bounds vs the float64 radius each 60 s over 15 days
    pairs, dd = sorted(leo(), key=lambda x: x[0].bstar), np.arange(0, 15, 60 / 86400)
    for m, c in pairs[:20] + pairs[-20:] + pairs[::500]:                    # orbits that grow, that decay, and others
        lo, hi, _ = bounds(m, JD, FR, 15)
        e, r, _ = c.sgp4_array(np.full(dd.size, JD), FR + dd)
        rn = np.linalg.norm(r[(e == 0) & alive(m, age(m, dd))], axis=1)
        assert rn.size == 0 or (lo <= rn.min() and rn.max() <= hi)


def test_catalog_formats(tmp_path):   # OMM JSON and 3LE give the same satellites. A bad OMM record is skipped.
    ms = [m for m, _ in leo()[::50]]
    (tmp_path / 'c.json').write_text(json.dumps([exporter.export_omm(m, 'X') for m in ms] + [{'NORAD_CAT_ID': 1}]))
    (tmp_path / 'c.tle').write_text(''.join('X\n%s\n%s\n' % exporter.export_tle(m) for m in ms))
    for name in ('c.json', 'c.tle'):
        out = load_sats(tmp_path / name)
        assert [i for i, _ in out] == [m.satnum for m in ms]
        for (_, a), m in zip(out, ms): assert np.allclose(a.sgp4(JD, FR)[1], m.sgp4(JD, FR)[1], atol=0.02)   # km
```

```python
"""End to end: prep -> backends -> pass sets vs the float64 golden reference (+-1 step)."""
import json, math, os, subprocess
import numpy as np
import pytest
from sgp4 import exporter
from sgp4.api import Satrec, WGS72, jday
from skyfield.api import EarthSatellite, load, wgs84
from sv.post import compare, decode
from sv.prep import GRP, JOB, REC, STA, TAB, is_leo, load_masks, load_sats, load_stations, prep
from sv.ref import ref
from conftest import CAT, ROOT, STATIONS, T0

SVCPU = os.environ.get('SV_CPU', str(ROOT / 'rust/target/release/svcpu'))
LAUNCH = 20000                                     # steps per launch block: each test job has 3 or more blocks


def test_contract_sizes():
    assert (JOB.itemsize, REC.itemsize, STA.itemsize, GRP.itemsize, TAB.itemsize) == (40, 168, 56, 191488, 518400)


def eccentric(path):   # 3 synthetic objects at the edge of the LEO filter (longest passes: 44 to 49 min) and 1 in 1000
    jd, fr = jday(*T0)  # real satellites. Then the job has more than 20,000 passes: 99.99 % permits 2 with no match.
    out = [x for i, s in load_sats(CAT, Satrec) if i % 1000 == 1 for x in ('REAL', *exporter.export_tle(s))]
    for n, (e, rev, inc) in enumerate([(0.192, 11.29, 33.0), (0.205, 11.6, 51.0), (0.22, 11.26, 5.0)]):
        s = Satrec(); s.sgp4init(WGS72, 'i', 99001 + n, jd + fr - 2433283.0, 1e-5, 0.0, 0.0, e, math.radians(50),
                                 math.radians(inc), 0.0, rev * math.tau / 1440, math.radians(100))   # epoch: T0 - 1.5 d
        out += ['ECC', *exporter.export_tle(s)]
    path.write_text('\n'.join(out) + '\n'); return str(path)


@pytest.fixture(scope='module', params=['mixed', 'eccentric'])
def job(request, tmp_path_factory):
    d = tmp_path_factory.mktemp(request.param)
    if request.param == 'eccentric':               # 117 stations, default masks, 3 days
        cat, st, masks, days, keep = eccentric(d / 'ecc.tle'), STATIONS, None, 3, lambda i: True
    else:                                          # 2 station groups, 1 jagged mask, 1 flat mask, 1 isimp satellite
        cat, st, masks, days = CAT, STATIONS * 2, str(d / 'masks.json'), 0.5
        open(masks, 'w').write('{"KSAT:Svalbard": [%s], "Aws:Ohio": 10}' % ','.join(str(5 + 10 * (a // 90 % 2)) for a in range(360)))
        isimp = next((i for i, s in load_sats(CAT) if is_leo(s) and s.isimp), 0)
        keep = lambda i: i % 197 == 1 or i == isimp
    prep(cat, st, masks, T0, days, 1.0, d, keep=keep)
    assert request.param == 'mixed' or {99001, 99002, 99003} <= set(json.load(open(d / 'meta.json'))['sat_ids'])
    return d, ref(cat, st, masks, d), cat, st, masks


def check(out, gold):
    c = compare(decode(out), gold)
    assert c['n_a'] > 20000 and c['ok'], c


@pytest.mark.skipif(not os.path.exists(SVCPU), reason='build rust first')
def test_cpu(job):
    d, gold = job[:2]; subprocess.run([SVCPU, d, d / 'cpu.bin', str(LAUNCH)], check=True); check(d / 'cpu.bin', gold)


def test_metal(job):
    pytest.importorskip('mlx.core')
    from sv.metal import run
    d, gold = job[:2]; run(d, d / 'metal.bin', launch=LAUNCH); check(d / 'metal.bin', gold)


def test_golden(job):   # golden pass edges vs Skyfield altaz (other geometry code). Longest pass vs tail.
    d, gold, cat, st, masks = job; m = json.load(open(d / 'meta.json')); ts = load.timescale(builtin=True)
    assert gold['dur'].max() <= np.fromfile(d / 'job.bin', JOB)['tail'][0]
    sats, st = dict(load_sats(cat, Satrec)), load_stations(st); md = load_masks(masks, st)
    jag = gold[(gold['key'] >> 30 & 0x3FFF) == m['stations'].index('KSAT:Svalbard')][:150]
    for key, dur in np.concatenate([gold[np.random.default_rng(1).choice(len(gold), 150, replace=False)], jag]):
        s, j, k, dur = int(key) >> 44, int(key) >> 30 & 0x3FFF, int(key) & 0x3FFFFFFF, int(dur)
        if k == 0 or k + dur >= m['n_step']: continue                       # a pass that the job start or end cuts
        t = ts.utc(*m['t0_utc'][:5], m['t0_utc'][5] + np.array([k - 1, k, k + dur - 1, k + dur]) * m['dt_s'])
        alt, az, _ = (EarthSatellite.from_satrec(sats[m['sat_ids'][s]], ts) - wgs84.latlon(st[j][1], st[j][2], st[j][3] * 1000)).at(t).altaz()
        near = np.array([md[j][(az.degrees.astype(int) + o) % 360] for o in (-1, 0, 1)])   # mask bins around the azimuth
        hi, lo = alt.degrees - near.min(0), alt.degrees - near.max(0)
        assert lo[0] < 0.02 and hi[1] > -0.02 and hi[2] > -0.02 and lo[3] < 0.02           # degrees
```

---

## 7. Steps (milestones for agentic coding)

### 7.1 How to use this section

1. Give one milestone to one coding agent at a time. Use a Sonnet-class model for coding and an Opus-class model for the review of each milestone.
2. Give the agent: `AGENTS.md` (section 13), this plan, and the milestone card.
3. The agent must run the acceptance commands. The agent must paste their output into the pull request.
4. Do not start a milestone before the milestones that it depends on pass.
5. Path rule: run all `python -m sv` and `pytest` commands in `py/`. Thus all data paths and job paths in these commands start with `../`.
6. Set the storage variables of section 5.1 in each new shell. Also set `START` (the `export START` line of the job commands below).
7. The column "User" shows the work that only a person can do. The agent does all other work.
8. If a command can run for more than 10 min, start it in the background with a log file. Then check for the output file. Examples of such commands: Vitis HLS, Vivado, `ref` for `full100`, and the full job on P2. Example (in `py/`):
   ```sh
   nohup sh -c '../rust/target/release/svcpu ../runs/full ../runs/full/pass.bin; echo "exit $?"' > ../runs/full/svcpu.log 2>&1 &
   tail -1 ../runs/full/svcpu.log && ls -l ../runs/full/pass.bin
   ```
   The run is complete when the last line of the log is `exit 0`. A different exit number is an error.

| ID | Name | Machine | Depends on | Agent | User |
|---|---|---|---|---|---|
| M0 | Repository skeleton | Mac | — | All | Makes the empty remote repository. Installs the Xcode command line tools. |
| M1 | Data download and masks | Mac | M0 | All of option A | Only for option B of section 10.2: has the Space-Track account and types the commands with the password. |
| M2 | Host: prep, ref, post | Mac | M1 | All | — |
| M3 | Core header + P2 Rust CPU | Mac | M2 | All | — |
| M4 | P3 Metal | Mac | M3 | All | — |
| M5 | P4 CUDA | Win10 | M3 | Builds and runs through `ssh` | One-time setup of section 9.2 (driver, CUDA, Build Tools, OpenSSH). |
| M6 | P5 HLS C simulation | Mac | M3 | All | — |
| M7 | P5 HLS synthesis and co-simulation | Win10 | M6 | Runs Vitis HLS through `ssh` | Installs Vitis 2024.1. |
| M8 | P5 bitstream and board run | Win10 + ZCU104 | M7 | Runs Vivado and the board through `ssh` | SD card, boot switches, cables, power, output drive. |
| M9 | Full job benchmark on all platforms | all | M4, M5, M8 | Runs and compares | Reads the wall power meter. |
| M10 | Optional tuning (only with a measured need) | any | M9 | — | Decides. |

Jobs. Each job has one folder. Run these commands in `py/`. The milestone cards tell you when to make each job.

```sh
export START=2026-12-06T00:00:00    # use 00:00 UTC of the day after the catalog download
mkdir -p ../runs
uv run python -c "import json; json.dump({'KSAT:Svalbard': [5 + 10 * (a // 90 % 2) for a in range(360)], 'Aws:Ohio': 10}, open('../runs/masks_test.json', 'w'))"
# small job: about 300 satellites, 1 day, 2 test masks. For the comparison with golden on each platform.
uv run python -m sv prep --cat ../data/catalog.json --masks ../runs/masks_test.json --start $START --days 1 --every 50 --out ../runs/small
# co-simulation job: about 30 satellites, 346 steps, 1 band, 1 group. For Vitis HLS.
uv run python -m sv prep --cat ../data/catalog.json --start $START --days 0.004 --every 500 --out ../runs/cosim
# 1-day job: all LEO, 1 day. For the time measurement on each platform.
uv run python -m sv prep --cat ../data/catalog.json --masks ../data/masks.json --start $START --days 1 --out ../runs/d1
# full job, and a 1 % sample of it for the golden reference.
uv run python -m sv prep --cat ../data/catalog.json --masks ../data/masks.json --start $START --days 15 --out ../runs/full
uv run python -m sv prep --cat ../data/catalog.json --masks ../data/masks.json --start $START --days 15 --every 100 --out ../runs/full100
```

`--every N` keeps only the satellites with a NORAD number that is a multiple of N.

### 7.2 M0: Repository skeleton

- Goal: the tree of section 4 with empty files, `.gitignore`, `README.md`, `AGENTS.md`, `docs/PLAN.md`.
- Do:
  1. Set the storage variables of section 5.1.
  2. If `uv --version` or `cargo --version` fails, install the tool with the command of section 5.1.
  3. Write `py/pyproject.toml` from 6.3, and an empty `py/sv/__init__.py`.
  4. Write `py/.python-version` with the one line `3.12`.
  5. Run `cd py && uv sync --extra dev`. This command writes `py/uv.lock`.
  6. Commit the tree. Include `py/.python-version` and `py/uv.lock`.
- Accept:
  1. `uv run python -c "import sgp4, skyfield, numpy"` gives no error.
  2. `git status` shows no data files and no cache files.
  3. `git ls-files py/.python-version py/uv.lock` prints the two file names.

### 7.3 M1: Data download and masks

- Goal: files 6.7 and 6.8 (`fetch.py` and the CLI), `data/catalog.json`, `data/catalog.txt`, `data/groundstations/*.json`, `data/masks.json`, `data/masks.txt`.
- Do: copy the listings 6.7 and 6.8 (`fetch.py`, `__main__.py`). Then follow section 10 exactly.
- Accept (run in `py/`):
  1. `uv run python -c "import json; print(len(json.load(open('../data/catalog.json'))))"` prints about 16,900 (CelesTrak `active`, all orbits) or about 29,000 (Space-Track LEO query).
  2. `cat ../data/catalog.txt` shows the source and the download time.
  3. `uv run python -c "import glob, json; print(sum(len(json.load(open(p))['features']) for p in glob.glob('../data/groundstations/*.json')))"` prints 117.
  4. `data/masks.json` exists. If you have no mask data, its content is `{}`.

### 7.4 M2: Host (prep, ref, post)

- Goal: files 6.4, 6.5, and 6.6.
- Do: copy the listings. Make the small job (section 7.1). Then make its golden reference:
  ```sh
  uv run python -m sv ref --cat ../data/catalog.json --masks ../runs/masks_test.json --out ../runs/small
  ```
- Accept:
  1. `prep` prints a line such as `{'n_sat': 331, 'n_grp': 1, 'n_step': 86400, 'tail': 1555, 'n_band': 5}`. The numbers depend on the catalog. `n_grp` must be 1.
  2. `ls -l ../runs/small` shows: `job.bin` 40 B, `sat.bin` = n_sat × 168 B, `grp.bin` 191,488 B, `tab.bin` = n_band × 518,400 B.
  3. `uv run python -c "import json; m = json.load(open('../runs/small/meta.json')); print(len(m['stations']), len(m['sat_ids']))"` prints 117 and n_sat.
  4. `ref` prints the number of golden passes (more than 100,000) and writes `../runs/small/ref.npy`. It runs for about 80 s.
  5. `uv run python -m sv prep --cat ../data/catalog.json --stations '../nothing/*.json' --start $START --days 1 --out ../runs/bad` stops with the message `no LEO satellites or no stations`.

### 7.5 M3: Core header and P2 Rust CPU

- Goal: files 6.1, 6.2, 6.10, and 6.16.
- Do:
  ```sh
  cd ../rust && cargo build --release && cd ../py
  ../rust/target/release/svcpu ../runs/small ../runs/small/pass.bin
  uv run python -m sv cmp ../runs/small/pass.bin ../runs/small/ref.npy
  uv run python -m sv csv ../runs/small && head -3 ../runs/small/passes.csv
  SV_CAT=../data/catalog.json uv run pytest -q
  ```
  `cargo build` writes `rust/Cargo.lock`. Commit this file. Then make the 1-day job (section 7.1). Measure P2 on it (section 8.4):
  ```sh
  /usr/bin/time -p ../rust/target/release/svcpu ../runs/d1 ../runs/d1/pass.bin
  ```
- Accept:
  1. `cmp` prints `'ok': True`. Its exit code is 0.
  2. pytest prints `8 passed, 2 skipped`. The 2 Metal tests need MLX and `metal.py`, which come in M4.
  3. `README.md` has the P2 time of the 1-day job.
  4. `git ls-files rust/Cargo.lock` prints the file name.

### 7.6 M4: P3 Metal

- Goal: file 6.9.
- Do:
  ```sh
  uv sync --extra metal --extra dev
  uv run python -m sv metal ../runs/small
  uv run python -m sv cmp ../runs/small/pass_metal.bin ../runs/small/ref.npy
  /usr/bin/time -p uv run python -m sv metal ../runs/d1
  uv run python -m sv cmp ../runs/d1/pass_metal.bin ../runs/d1/pass.bin
  SV_CAT=../data/catalog.json uv run pytest -q
  ```
- Accept:
  1. The two `cmp` commands print `'ok': True`.
  2. pytest prints `10 passed`.
  3. `README.md` has the P3 time of the 1-day job.

### 7.7 M5: P4 CUDA (Win10)

- Goal: file 6.11 compiles, agrees with golden, and has a measured time.
- Do: section 9.2.
- Accept:
  1. On the Mac, `uv run python -m sv cmp ../runs/small/pass_cuda.bin ../runs/small/ref.npy` prints `'ok': True`.
  2. On the Mac, `uv run python -m sv cmp ../runs/d1/pass_cuda.bin ../runs/d1/pass.bin` prints `'ok': True`.
  3. `README.md` has the P4 time of the 1-day job. The estimate is 0.2 s to 0.5 s. If the measured time is more than 2 s, see risk R11.

### 7.8 M6: P5 HLS C simulation (Mac)

- Goal: files 6.12 and 6.13 give the same pass set as P2.
- Do (the first 5 commands in the repository root):
  ```sh
  cd ..
  c++ -std=c++14 -O2 -Wno-unknown-pragmas -Ifpga/hls/mock -o runs/csim fpga/hls/sv_hls.cpp fpga/hls/tb.cpp
  c++ -std=c++14 -O2 -D__SYNTHESIS__ -Wno-unknown-pragmas -Ifpga/hls/mock -o runs/csim_syn fpga/hls/sv_hls.cpp fpga/hls/tb.cpp
  ./runs/csim runs/small runs/small/pass_csim.bin
  ./runs/csim_syn runs/small runs/small/pass_csim_syn.bin
  cd py
  uv run python -m sv cmp ../runs/small/pass_csim.bin ../runs/small/ref.npy
  uv run python -m sv cmp ../runs/small/pass_csim_syn.bin ../runs/small/ref.npy
  uv run python -m sv cmp ../runs/small/pass_csim.bin ../runs/small/pass.bin
  ```
- Accept:
  1. The three `cmp` commands print `'ok': True`.
  2. The third `cmp` (C simulation against P2) prints 100.0 for the two percentages.
- Note: do not compare the bytes of the C simulation output with the bytes of the P2 output. The record order is different. Also, a different compiler or different flags can move a pass edge by 1 step: the compiler can merge the `sinf` and `cosf` calls of one angle, or contract a multiply and an add. One measurement showed this for 4 of 1.5 million passes. `cmp` accepts ±1 step. With `-ffp-contract=off -fno-builtin` in the two builds, the pass sets are the same. On the Mac of section 0.2, the pass sets were the same without these flags.

### 7.9 M7: P5 HLS synthesis and co-simulation (Win10)

- Goal: an IP in `fpga/hls/sv_prj/sol/impl/ip` and a synthesis report.
- Do: section 9.3 steps 1 to 6.
- Accept:
  1. `cmp` of `pass_csim.bin` (Vitis C simulation) against the P2 output of the co-simulation job prints `'ok': True`.
  2. `cmp` of `pass_cosim.bin` against `pass_csim.bin` prints `'ok': True` and 100.0 for the two percentages.
  3. The synthesis report shows II = 2 for the loop in `pos`.
  4. The synthesis report shows II = 1 for the loops in `scan`, `bits`, and `store`.
  5. The synthesis report shows an estimated clock period of not more than 4.0 ns.
  6. The synthesis report shows 16 URAM for `tin` and `tmb`.
  7. One lane uses not more than 40 % of each resource (DSP, LUT, BRAM, URAM). Then 2 lanes fit.
- If a check fails: see section 12 (risks R1 to R4, R12, R13, R18).

### 7.10 M8: P5 bitstream and board run

- Goal: `sv.bit` + `sv.hwh` with N lanes, and a pass set from the board.
- Do: section 9.3 steps 7 to 14.
- Accept:
  1. `bd.tcl` completes with no error. `timing.rpt` shows WNS ≥ 0.
  2. `cmp` of the board output of the small job against `../runs/small/ref.npy` prints `'ok': True`.
  3. `cmp` of the board output of the 1-day job against `../runs/d1/pass.bin` prints `'ok': True`.
  4. `README.md` has the compute time and the end-to-end time of the 1-day job on the board.

### 7.11 M9: Full job benchmark

- Goal: the table of section 11.2 with measured numbers.
- Note: X is the number of LEO satellites in your catalog. With the CelesTrak catalog, X is about 16,100, and the times are about 0.55 × the times of section 11.2. X ≈ 29,000 needs the Space-Track catalog.
- Do:
  1. Make the jobs `full` and `full100` (section 7.1).
  2. Copy the two job folders to the PC and to the board (on the Mac, in the repository root). Do this before a backend writes its output into these folders:
     ```sh
     scp -r runs/full runs/full100 win:C:/sgp4pass/runs/
     scp -r runs/full runs/full100 zcu:sv/
     ```
  3. Make the golden reference of `full100`: `uv run python -m sv ref --cat ../data/catalog.json --masks ../data/masks.json --out ../runs/full100`. This takes 10 to 20 min.
  4. Run P2, P3, P4, and P5 on `full100`. Compare each output with `../runs/full100/ref.npy`.
  5. Run P2, P3, P4, and P5 on `full` with the procedure of section 8.4. On the board, write the output to the fast drive (section 9.3, step 14). Compare the P3, P4, and P5 outputs with the P2 output.
- Accept:
  1. All `cmp` commands print `'ok': True`.
  2. The table has, for each platform: compute time, end-to-end time, wall power, passes, and output size.

### 7.12 M10: Optional tuning

If M9 shows the need for more speed, do one tuning step and measure again. Candidates, in order of expected gain:

1. P5: if the utilization and the timing report permit it, add one more lane or use 300 MHz.
2. P5: 2 mask tests for each cycle in `scan` (cycles for each item from about 2.8 to about 2.0).
3. P4/P3: sort the satellites in a band by inclination to decrease warp divergence.
4. All: 1° cells in place of 2° cells (4× table size, fewer maybe tests).

---

## 8. Test harness and acceptance criteria

### 8.1 Tests

| Test | File | What it checks | Limit |
|---|---|---|---|
| Contract sizes | `test_pass.py::test_contract_sizes` + `static_assert` in the header | Struct sizes on host and device | Exact |
| Position | `test_pos.py::test_position_error` | float32 core against python-sgp4 float64: 1 in 50 LEO satellites + 1 `isimp` satellite, 15 days, 8 samples a day | median < 10 m, maximum < 200 m, same error state |
| Radius bounds | `test_pos.py::test_radius_bounds` | `bounds` of `prep.py` against the float64 radius each 60 s for 15 days: the 20 lowest BSTAR, the 20 highest BSTAR, 1 in 500 others | No sample out of the bounds |
| Catalog formats | `test_pos.py::test_catalog_formats` | OMM JSON and 3LE input give the same satellites. A bad OMM record is skipped. | Position difference < 20 m |
| P2 passes | `test_pass.py::test_cpu` | Rust CPU against golden on 2 jobs (below), launch blocks of 20,000 steps | `compare` gives `ok` |
| P3 passes | `test_pass.py::test_metal` | Metal against golden on the same 2 jobs | same |
| Golden | `test_pass.py::test_golden` | 300 golden pass edges against Skyfield `altaz`. The longest golden pass against `tail`. | 0.02° |
| P4 passes | manual (M5) | CUDA against golden (small job) and against P2 (1-day job) | `cmp` gives `ok` |
| P5 passes | manual (M6, M7, M8) | HLS C simulation, co-simulation, and board against golden and P2 | `cmp` gives `ok` |

The 2 pytest jobs:

- `mixed`: 1 in 197 LEO satellites + 1 `isimp` satellite, 234 stations (2 groups: each station 2 times), 0.5 day, 1 jagged mask, 1 flat 10° mask.
- `eccentric`: 3 synthetic objects with e = 0.19 to 0.22 and 11.26 to 11.6 rev/day, and 1 in 1,000 real satellites (15 to 17 satellites in all), 117 stations, 3 days.
  - The longest passes of the 3 objects are 2,635 to 2,956 steps. The fixture stops if one of the 3 objects is not in the job.
  - The real satellites make the job larger than 20,000 passes (25,097 with the 3LE catalog, 28,997 with the OMM catalog). Thus the 99.99 % limit permits 2 passes with no match, as on a large job.
  - If this test fails after a catalog update because the job has 20,000 passes or fewer, change `i % 1000` to `i % 500`. Do not lower the floor.
  - With the earlier `tail` formula, 3 tests of this job fail.

The test start time is 00:00 UTC, 2 days after the median epoch of the catalog. Thus the tests work with a catalog of any date.

`compare` gives `ok` when all of these are true:

1. ≥ 99.99 % of the passes of each set have a pass in the other set with the same satellite, the same station, and AOS and LOS within ±1 step.
2. The two pass counts differ by not more than 0.01 %.
3. No set has two passes with the same satellite, station, and AOS step.

The match of rule 1 is not one-to-one: two passes of one set can match the same pass of the other set. Rule 2 (the pass counts) is the limit for this effect. The test jobs must have more than 20,000 passes (`check` in `test_pass.py`).

### 8.2 Why ±1 step and 99.99 %

1. At a mask crossing, the elevation is very near the limit. A difference in the last float32 bit can move the crossing by one step.
2. Measured on job A of section 0.2 (735,546 P2 passes): 406 passes differ from golden by 1 step, and 11 have no match. Each pass with no match is at a jagged test mask. There, the elevation is at the mask limit for one step. Then one platform gives one pass and the other platform gives two passes, or a pass of 1 step is in only one set.
3. A larger difference is a bug. The test fails for it.

### 8.3 Audit procedures (done for section 0.2, not part of pytest)

If you change `bounds`, `tables`, or the `tail` formula, do these audits again. The audit scripts are in the research folder (`.scratch/fixtmp/rb_all.py`, `audit.py`, `tail0.py`). They are not a part of the new repository. For a new catalog, M9 step 4 (`full100` against golden) is the check. If that check fails, write the audit scripts from the 3 procedures below and run them on the new catalog.

1. Radius bounds, all satellites. For each LEO satellite, compute the float64 radius each 30 s of the job with python-sgp4 (`sgp4_array`). Ignore the samples with an error and the samples where `alive` is false. Each remaining radius must be in [r_lo, r_hi] of `bounds`.
2. Cell tables. For a job folder, compute the float64 visibility of each (satellite, station, sampled step) with the method of `ref.py`. Compute the cell of each sample. Each visible sample must have its sure bit or its maybe bit in `tab.bin`. Each sample with a sure bit must be visible.
3. Tail. In the golden output of each test job, the longest pass must be ≤ `tail`. For the 1-day job with 0° masks, the longest P2 pass of each satellite must be ≤ the bound of that satellite.

### 8.4 Benchmark procedure

1. Use the same job folder for all platforms.
2. Run each backend 3 times. Report the second and third runs (the first run includes compile and cache warm-up).
3. Measure the time with these commands:

| Platform | Command | Value |
|---|---|---|
| P2 (Mac) | `/usr/bin/time -p ../rust/target/release/svcpu ../runs/d1 ../runs/d1/pass.bin` | `real` |
| P3 (Mac) | `/usr/bin/time -p uv run python -m sv metal ../runs/d1` | `real` (includes the Python start and the kernel compile) |
| P4 (Win10) | `ssh win 'powershell -Command "(Measure-Command { C:\sgp4pass\cuda\svcuda.exe C:\sgp4pass\runs\d1 C:\sgp4pass\runs\d1\pass_cuda.bin }).TotalSeconds"'` | printed seconds |
| P5 compute (board) | `python3 svfpga.py d1 /dev/null` in the `ssh zcu "sudo bash -lc '...'"` form of section 9.3, step 14 | printed seconds (the time of all kernel calls, without the bitstream load) |
| P5 end-to-end (board) | `python3 svfpga.py d1 /mnt/out/pass_fpga.bin` in the same form | printed seconds |

4. Measure the power with a plug-in wall power meter between the wall socket and the power supply of the machine.
   - Read the idle power for 1 min before the run.
   - Read the power each 10 s during the run. Use a job that runs for 1 min or more (the full job, or the 1-day job in a loop).
   - Report the idle power, the mean run power, and the energy = mean run power × time.
5. Report: job size, time, passes, output bytes, and the result of `cmp`.

---

## 9. Tutorials

### 9.1 Daily loop on the Mac

```sh
cd sgp4pass/py
export START=2026-12-06T00:00:00    # the job start, as in section 7.1
uv run python -m sv prep --cat ../data/catalog.json --masks ../data/masks.json --start $START --days 1 --out ../runs/d1
(cd ../rust && cargo build --release) && ../rust/target/release/svcpu ../runs/d1 ../runs/d1/pass.bin
uv run python -m sv metal ../runs/d1                    # writes ../runs/d1/pass_metal.bin
uv run python -m sv cmp ../runs/d1/pass_metal.bin ../runs/d1/pass.bin
uv run python -m sv csv ../runs/d1                      # reads ../runs/d1/pass.bin, writes ../runs/d1/passes.csv
SV_CAT=../data/catalog.json uv run pytest -q
```

Notes:

1. `python -m sv csv` reads `pass.bin`. Keep the P2 output as `pass.bin`. Give the output of each other backend its own file name.
2. To print the station keys for a mask file: `uv run python -c "import json; print(*json.load(open('../runs/d1/meta.json'))['stations'], sep='\n')"`.

### 9.2 CUDA on the Win10 PC, operated from the Mac

One-time setup on the PC (user, PowerShell as administrator):

```powershell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType 'Automatic'
```

One-time setup on the Mac (user):

1. Add the PC to `~/.ssh/config` as host `win`.
2. Copy your public key to the PC. For an administrator account, the file is `C:\ProgramData\ssh\administrators_authorized_keys`. For a standard account, the file is `C:\Users\<name>\.ssh\authorized_keys`.
3. Clone the repository on the PC: `ssh win 'git clone <repository URL> C:\sgp4pass && mkdir C:\sgp4pass\runs'`.

Each build and run (on the Mac, in the repository root):

```sh
git push
ssh win 'cd /d C:\sgp4pass && git pull'
scp -r runs/small runs/d1 win:C:/sgp4pass/runs/
ssh win 'C:\sgp4pass\cuda\build.bat'
ssh win 'C:\sgp4pass\cuda\svcuda.exe C:\sgp4pass\runs\small C:\sgp4pass\runs\small\pass_cuda.bin'
ssh win 'powershell -Command "(Measure-Command { C:\sgp4pass\cuda\svcuda.exe C:\sgp4pass\runs\d1 C:\sgp4pass\runs\d1\pass_cuda.bin }).TotalSeconds"'
scp win:C:/sgp4pass/runs/small/pass_cuda.bin runs/small/
scp win:C:/sgp4pass/runs/d1/pass_cuda.bin runs/d1/
cd py
uv run python -m sv cmp ../runs/small/pass_cuda.bin ../runs/small/ref.npy
uv run python -m sv cmp ../runs/d1/pass_cuda.bin ../runs/d1/pass.bin
```

Notes:

1. `cuda/build.bat` holds the Visual Studio path. Thus the `ssh` commands have no path with spaces.
2. Do not use `-use_fast_math`. It changes the precision of `sinf` and `atan2f`.
3. If the display turns black for 2 s and the run fails, a launch was longer than the TDR limit. Give a smaller launch block as the third argument (for example `svcuda.exe IN_DIR OUT_FILE 43200`). Do not change the TDR registry value.
4. If Visual Studio is in a different folder, change the `vcvars64.bat` path in `cuda/build.bat`.

### 9.3 FPGA: from the Mac to the ZCU104

Steps 1 to 6 make the HLS IP (Win10, Vitis HLS 2024.1). Do the one-time setup of section 9.2 first.

1. On the Mac, in `py/`, make the co-simulation job (section 7.1) and its P2 output with launch blocks of 200 steps:
   ```sh
   ../rust/target/release/svcpu ../runs/cosim ../runs/cosim/pass.bin 200
   ```
   `prep` must print `'n_grp': 1`, `'n_band': 1`, and an `n_sat` of not more than 64. These are the limits of the `depth` values in `sv_hls.cpp`. If `n_sat` is more than 64, use a larger `--every` value.
2. Copy the job to the PC as `fpga/hls/job` (on the Mac, in the repository root):
   ```sh
   git push
   ssh win 'cd /d C:\sgp4pass && git pull && if exist fpga\hls\job rmdir /s /q fpga\hls\job'
   scp -r runs/cosim win:C:/sgp4pass/fpga/hls/job
   ```
3. Run Vitis HLS. The script does C simulation, synthesis, co-simulation, and IP export. The run can take more than 10 min. Thus start it in the background with a log file (section 7.1, rule 8):
   ```sh
   nohup caffeinate -i sh -c "ssh -o ServerAliveInterval=60 win 'C:\Xilinx\Vitis\2024.1\settings64.bat && cd /d C:\sgp4pass\fpga\hls && vitis-run --mode hls --tcl run_hls.tcl'; echo exit \$?" > runs/hls.log 2>&1 &
   tail -3 runs/hls.log
   ```
   - The run is complete when the last line of the log starts with `exit`. `exit 0` shows a run with no error.
   - `caffeinate -i` keeps the Mac awake during the run. If the Mac sleeps or the network drops, Windows OpenSSH can stop the remote run. If the log ends without an `exit` line, run the step again.
   - If the PC does not find `vitis-run`, use `vitis_hls -f run_hls.tcl` in the same command.
4. Copy the results to the Mac:
   ```sh
   scp win:C:/sgp4pass/fpga/hls/job/pass_csim.bin win:C:/sgp4pass/fpga/hls/job/pass_cosim.bin runs/cosim/
   scp win:C:/sgp4pass/fpga/hls/sv_prj/sol/syn/report/sv_hls_csynth.rpt runs/
   ```
5. Compare (in `py/`):
   ```sh
   uv run python -m sv cmp ../runs/cosim/pass_csim.bin ../runs/cosim/pass.bin
   uv run python -m sv cmp ../runs/cosim/pass_cosim.bin ../runs/cosim/pass_csim.bin
   ```
6. Read `runs/sv_hls_csynth.rpt`. Write these values of one lane into `README.md`: the II of each loop, the estimated clock period, DSP, LUT, BRAM, and URAM.

Steps 7 to 9 make the bitstream (Win10, Vivado 2024.1).

7. Calculate N (lanes). For each of DSP (1,728), LUT (230,400), BRAM (312), and URAM (96): lanes = floor(0.85 × total / use of one lane). N is the smallest of the 4 results, but not more than 3.
8. Run Vivado with N and 250 MHz. The run can take 1 to 3 hours (estimate). Thus start it in the background with a log file (section 7.1, rule 8). This example uses N = 2:
   ```sh
   nohup caffeinate -i sh -c "ssh -o ServerAliveInterval=60 win 'C:\Xilinx\Vivado\2024.1\settings64.bat && cd /d C:\sgp4pass\fpga\vivado && vivado -mode batch -source bd.tcl -tclargs 2 250'; echo exit \$?" > runs/vivado.log 2>&1 &
   tail -3 runs/vivado.log
   ```
   The run is complete when the last line of the log starts with `exit`. `caffeinate -i` keeps the Mac awake during the run. If the Mac sleeps or the network drops, Windows OpenSSH can stop the remote run. If the log ends without an `exit` line, run the step again.
9. Check the result.
   - If the last line is not `exit 0`, read `runs/vivado.log`.
   - If the log shows `timing is not met`, run step 8 again with 200 in place of 250. For a request of 200 MHz, the clock generator of the PS gives about 187.5 MHz, because its divider is an integer. `timing.rpt` shows the real clock period. Section 11.2 uses 187.5 MHz for the time estimate.
   - If the last line is `exit 0`, copy the files to the Mac:
     ```sh
     scp win:C:/sgp4pass/fpga/vivado/sv.bit win:C:/sgp4pass/fpga/vivado/sv.hwh win:C:/sgp4pass/fpga/vivado/timing.rpt win:C:/sgp4pass/fpga/vivado/utilization.rpt runs/
     ```

Steps 10 to 14 run on the board.

10. Prepare the board (user):
    1. Write the newest v3.1.x ZCU104 image (section 5.3) to a micro-SD card of 16 GB or more. Use balenaEtcher or Win32 Disk Imager.
    2. Set switch SW6 for SD boot: DIP 1 = ON, DIP 2, 3, 4 = OFF.
    3. Put the card in the board. Connect Ethernet to your router. Connect the power. Set the power switch to ON.
    4. Find the board address in the client list of the router (host name `pynq`). With a direct cable to the PC, the address is 192.168.2.99. Then set the PC network adapter to 192.168.2.1.
11. Set up the access (user, one time). The default password of the board is `xilinx`. The user types it into the terminal. The agent does not use it.
    1. On the Mac, add the board to `~/.ssh/config` as host `zcu` with user `xilinx`. Run `ssh-copy-id zcu`.
    2. Permit `sudo` without a password for the user `xilinx` on the board. Then no command line contains a password:
       ```sh
       ssh zcu
       echo 'xilinx ALL=(ALL) NOPASSWD: ALL' | sudo tee /etc/sudoers.d/xilinx      # sudo asks for the password one time
       sudo chmod 440 /etc/sudoers.d/xilinx
       exit
       ```
    3. If the board is on a network that other persons use, change the default password: run `passwd` on the board.
12. Copy the files (on the Mac, in the repository root):
    ```sh
    ssh zcu 'mkdir -p sv/small sv/d1'
    scp runs/sv.bit runs/sv.hwh fpga/pynq/svfpga.py zcu:sv/
    scp runs/small/job.bin runs/small/sat.bin runs/small/grp.bin runs/small/tab.bin zcu:sv/small/
    scp runs/d1/job.bin runs/d1/sat.bin runs/d1/grp.bin runs/d1/tab.bin zcu:sv/d1/
    ```
13. Do the first run on the board. PYNQ needs root and its virtual environment. `sudo bash -lc` gives the two: a root login shell reads `/etc/profile.d/pynq_venv.sh`.
    ```sh
    ssh zcu 'grep -i cma /proc/meminfo'
    echo "from pynq import Overlay; print(Overlay('sv.bit').sv_hls_0.register_map)" | ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 -'"
    ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py small small/pass_fpga.bin'"
    ```
    The printout must include these register names: `CTRL`, `job_1`, `job_2`, `sat_1`, `sat_2`, `grp_1`, `grp_2`, `tab_1`, `tab_2`, `recs_1`, `recs_2`, `s0`, `s1`, `g`, `k0`, `k1`, `cap`, `n_out`. If a name is different, change the names in the `put()` calls of `svfpga.py`.
14. Measure the 1-day job on the board:
    ```sh
    ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py d1 /dev/null'"                  # compute time
    ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py d1 /mnt/out/pass_fpga.bin'"     # end-to-end time
    ```
    - `/mnt/out` must be a fast drive: a USB 3 SSD (`ssh zcu 'sudo mkdir -p /mnt/out && sudo mount /dev/sda1 /mnt/out'`) or an NFS share of the Mac.
    - Do not write the output of the full job to the SD card. The SD card writes 10 MB to 30 MB each second, and the output is 1.96 GB.
    - Then compare on the Mac (in `py/`):
      ```sh
      scp zcu:sv/small/pass_fpga.bin ../runs/small/
      uv run python -m sv cmp ../runs/small/pass_fpga.bin ../runs/small/ref.npy
      ```
      Copy the 1-day output from the fast drive to `../runs/d1/pass_fpga.bin`. Compare it with `../runs/d1/pass.bin`.

---

## 10. Data acquisition guide (for an LLM agent)

### 10.1 Rules

1. Use OMM JSON, not TLE. Catalog numbers above 99,999 exist since 2026-07-11. The TLE format cannot hold them. python-sgp4 2.27 reads catalog numbers up to 339,999 from OMM (tested with 101,576).
2. Download each source only one time for each update.
   - CelesTrak updates every 2 hours. `fetch.py` stops if `data/catalog.json` is less than 2 hours old.
   - Space-Track permits one download of the `gp` class each hour, fewer than 30 requests each minute, and fewer than 300 requests each hour. Start the download at a random minute of the hour.
3. Credentials: the agent must not ask for a password, must not print it, and must not write it to a file, a log, or a command line. The user types the password into the terminal (section 10.2, option B).
4. Space-Track data has redistribution conditions. Source: the Space-Track user agreement (S15), read on 2026-12-05. You can redistribute the basic element sets if you cite the source. You must not transfer analysis results to other organizations without approval. A pass list is an analysis result.
   - Do not put Space-Track data, or pass lists that come from it, into a public repository.
   - Ask the user before you send such data to a third party. The user must read the current agreement.
5. `fetch.py` writes the source and the download time (UTC) into `data/catalog.txt`. Keep this file with the catalog.

### 10.2 Satellite catalog

Option A, no account (default):

```sh
cd py && uv run python -m sv fetch
```

- This downloads `https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json` to `data/catalog.json`. It also downloads the station files (section 10.3).
- The `active` group has all orbits and no debris. On 2026-12-05 the JSON form had 16,927 records, and 16,132 of them are LEO.
- 1,127 of these records have a catalog number above 99,999. The 3LE form of the group cannot hold them: it had 15,800 records (15,021 LEO).
- CelesTrak has no download for all on-orbit objects.

Option B, Space-Track account: about 29,000 LEO objects, debris included. The user (not the agent) types these lines:

```sh
cd py
printf 'Space-Track user: ';     read -r  SPACETRACK_USER
printf 'Space-Track password: '; read -rs SPACETRACK_PASS; echo
export SPACETRACK_USER SPACETRACK_PASS
uv run python -m sv fetch --source spacetrack
unset SPACETRACK_USER SPACETRACK_PASS
```

- `read -rs` does not show the password, and the password does not go into the shell history.
- The download writes `data/catalog.json`. If a catalog file from option A is there, move it to a different name first.
- The query is `class/gp/decay_date/null-val/epoch/>now-10/MEAN_MOTION/>11.25/ECCENTRICITY/<0.25/format/json`. The filter values are the LEO rule of this tool. They are not an official definition.
- The login URL is `https://www.space-track.org/ajaxauth/login` with the form fields `identity` and `password`. `fetch.py` stops with a message if the login fails.

`prep` keeps only the records that pass the LEO filter: mean motion > 11.25 rev/day, e < 0.25, near-earth SGP4.

Checks after the download (run in `py/`):

1. `data/catalog.txt` shows the source and the time.
2. The file is a JSON list. Each item has these fields: `OBJECT_ID`, `NORAD_CAT_ID`, `CLASSIFICATION_TYPE`, `EPOCH`, `MEAN_MOTION`, `ECCENTRICITY`, `INCLINATION`, `RA_OF_ASC_NODE`, `ARG_OF_PERICENTER`, `MEAN_ANOMALY`, `EPHEMERIS_TYPE`, `ELEMENT_SET_NO`, `REV_AT_EPOCH`, `BSTAR`, `MEAN_MOTION_DOT`, `MEAN_MOTION_DDOT`.
3. `prep` skips a record with a missing or incorrect field and prints, for example, `load_sats: skipped 3 bad OMM records of 16927`. If the count is more than 1 % of the records, stop and tell the user.
4. Count the old element sets:
   ```sh
   uv run python -c "import json, datetime as d; c = json.load(open('../data/catalog.json')); lim = (d.datetime.now(d.timezone.utc) - d.timedelta(days=10)).isoformat(); print(sum(x['EPOCH'] < lim for x in c), 'of', len(c), 'records are older than 10 days')"
   ```
   If more than 1 % of the records are older than 10 days, tell the user. Old elements give large position errors.
5. `prep` prints `n_sat`. Write it into the run notes.

### 10.3 Ground stations

`python -m sv fetch` downloads 8 GeoJSON files (MIT license) from the Brahe repository to `data/groundstations/`: atlas, aws, dsn, ksat, leaf, nen, ssc, viasat. The URL has a fixed commit. Thus the files do not change.

- Total: 117 stations.
- Each feature has `geometry.coordinates = [longitude, latitude]` in degrees (geodetic, WGS-84), and `properties.name` and `properties.provider`.
- A third coordinate is optional: the height above the WGS-84 ellipsoid in metres. If it is not there, the height is 0. A height above mean sea level is also satisfactory: the difference changes the elevation by less than 0.01°.
- The station key in this tool is `provider:name`. The provider names are `Atlas`, `Aws`, `KSAT`, `Leaf Space`, `NASA DSN`, `NASA NEN`, `Viasat`, and `ssc`. Examples: `KSAT:Svalbard`, `Aws:Ohio`, `ssc:Esrange Space Center`.
- To print all station keys of a job: section 9.1, note 2.

To add your own stations, write a file in the same format into `data/groundstations/`. Example (`data/groundstations/mine.json`, station key `Mine:Roof 1`):

```json
{"type": "FeatureCollection", "features": [
  {"type": "Feature", "geometry": {"type": "Point", "coordinates": [10.0, 50.0, 300.0]},
   "properties": {"name": "Roof 1", "provider": "Mine"}}
]}
```

Optional: SatNOGS stations. Run this script one time in `py/`.

- It downloads the station list to `data/satnogs_stations.json`. The source code of SatNOGS Network has no paging for this list: one request gives all stations. The loop also follows a `Link` header if the server sends one.
- It adds the online stations that have a position as `data/groundstations/satnogs.json`. If a station has no altitude, the script uses 0.
- It adds the `min_horizon` value of each station as a flat mask. If the value is not in [0, 90], the station gets the default 5° (on 2026-12-05, 4 offline records had a value out of range: three with 360 and one with 280).
- License: SatNOGS gives its data with the CC BY-SA license. If you publish station data, name the source and keep the license.
- Status: the conversion was tested with 315 online stations. The download loop is **not run** against SatNOGS: the server did not answer when this revision was made. The loop was tested only with a local stand-in server that sends `Link` headers. After the run, check the printed counts.

```python
import json, re, time, urllib.request
out, url = [], 'https://network.satnogs.org/api/stations/?format=json'
while url:                                   # one request, or one request for each page (1 s apart)
    r = urllib.request.urlopen(url); out += json.load(r); time.sleep(1)
    nxt = re.search(r'<([^>]+)>; rel="next"', r.headers.get('Link', '')); url = nxt and nxt.group(1)
json.dump(out, open('../data/satnogs_stations.json', 'w'))
s = [x for x in out if x['status'] == 'Online' and x['lat'] is not None and x['lng'] is not None]
print(len(out), 'stations,', len(s), 'online with a position')
json.dump({'type': 'FeatureCollection', 'features': [{'type': 'Feature',
           'geometry': {'type': 'Point', 'coordinates': [x['lng'], x['lat'], x['altitude'] or 0]},
           'properties': {'name': f"{x['id']} {x['name']}", 'provider': 'SatNOGS'}} for x in s]},
          open('../data/groundstations/satnogs.json', 'w'))
m = json.load(open('../data/masks.json'))
m.update({f"SatNOGS:{x['id']} {x['name']}": x['min_horizon'] for x in s if 0 <= x['min_horizon'] <= 90})
json.dump(m, open('../data/masks.json', 'w'))
```

### 10.4 Masks

The file `data/masks.json` is a JSON object.

- The key is the station key.
- The value is one number (a flat mask in degrees) or a list of 360 numbers. Number i is the minimum elevation in degrees for the azimuth range [i°, i+1°). Azimuth 0° is north, and 90° is east.
- All values must be in [0, 90].
- A station that is not in the file gets 5°.
- `prep` stops with a message if a key is not a station key, or if a value is not 1 number or 360 numbers in [0, 90].

Example (the list is shortened here):

```json
{ "KSAT:Svalbard": 5, "Aws:Ohio": [7, 7, 8, 8, "... 360 numbers ..."] }
```

If you have no mask data, write `{}` into `data/masks.json`.

Sources, in order of preference:

1. Data from the station operator. Commercial operators (KSAT, AWS, SSC, Leaf Space, Atlas) do not publish masks. AWS Ground Station masks are under NDA.
2. SatNOGS stations: the field `min_horizon` (one number). Section 10.3 has the script.
3. Terrain from a digital elevation model: the PVGIS `printhorizon` service. See the procedure below.
4. No data: do nothing. The default is 5°.

PVGIS procedure (the reply format was checked with one request on 2026-12-05):

1. Request `https://re.jrc.ec.europa.eu/api/v5_3/printhorizon?lat=LAT&lon=LON&outputformat=json`. Send fewer than 30 requests each second.
2. The reply has 49 points in `outputs.horizon_profile`. Each point has `A` (azimuth, 7.5° apart, from −180 to 180, where 0 = south and 90 = west) and `H_hor` (horizon height in degrees).
3. Convert the azimuth: `az_north = (180 + A) % 360`.
4. For each 1° bin, use the larger of the two PVGIS points around the bin.
5. Use the larger of this terrain value and 5°. If the station operator gives a value below 5°, use the operator value.
6. If PVGIS replies with HTTP 400 (for example for Svalbard, Antarctica, or a station near the sea), keep the default 5° and write this into `data/masks.txt`.
7. Read the PVGIS terms of use before you request many stations.

```python
import json, urllib.request
def pvgis_mask(lat, lon):   # 360 numbers: terrain mask in degrees, bin i = azimuth [i, i+1), 0 = north, 90 = east
    u = f'https://re.jrc.ec.europa.eu/api/v5_3/printhorizon?lat={lat}&lon={lon}&outputformat=json'
    h = json.load(urllib.request.urlopen(u))['outputs']['horizon_profile'][:-1]   # 48 points, from north (A = -180)
    el = [p['H_hor'] for p in h]
    return [max(5.0, el[int(i // 7.5) % 48], el[(int(i // 7.5) + 1) % 48]) for i in range(360)]
```

`data/masks.txt` has one line for each key of `data/masks.json`: `station key | source | date | note`. Example: `Aws:Ohio | PVGIS 5.3 printhorizon | 2026-12-05 | max(5, terrain)`. The agent must write this file.

---

## 11. Performance

### 11.1 Measured on the Mac (1-day job: 15,021 LEO × 117 stations × 86,400 steps, 5° masks)

| Item | Value |
|---|---|
| `prep` | 1.6 s (52 bands, `tail` = 2,613 steps) |
| P2 Rust CPU (14 cores) | 13.8 s (1.30 × 10^9 satellite-steps → 9.4 × 10^7 satellite-steps/s) |
| P3 Metal (32-core GPU) | 0.64 s for `run()` (kernel launch and file write), 0.7 s for the full command with the Python start (2.0 × 10^9 satellite-steps/s) |
| Passes | 8,470,842 (67.8 MB). With 0° masks: 10,436,294. |
| Same job from the OMM catalog (16,132 LEO, 55 bands) | P2 15.2 s, P3 0.76 s, 9,122,420 passes |
| Maybe tests for each step | 2.35 with bands (15.3 with one table, where P2 needs 20.5 s) |
| Sure bits for each step | 2.43 |
| `decode` of one output file | 0.3 s, 0.5 GB of memory |
| `cmp` of two output files | 2.0 s, 0.7 GB of memory |
| `csv` | 11 s, 0.7 GB of memory, 665 MB file (8.47 million rows) |
| Largest FPGA call (1,024 satellites of one band, 1 launch block) | 586,311 passes (the default `cap` is 2,097,152) |
| FPGA cycle model, `pos` at II = 2 | 2.79 cycles for each item, 2.82 cycles for each satellite-step (tail steps and empty batch slots included) |
| FPGA cycle model, `pos` at II = 1 | 2.74 cycles for each satellite-step (sample: 1 batch in 4). `pos` at II = 3: 3.38. |

The cycle model is a C++ program of 35 lines (`.scratch/fixtmp/cyc2.cpp` in the research folder, not a part of the new repository). It replays the item sequence of the kernel on the 1-day job. `pos` gives one item each 2 cycles. A FIFO holds 16 items. `scan` uses max(1, maybe count) cycles for each item. It is a model, not a simulation of the RTL.

- The model has no cost for `edge` and `store`, and no cost for the start and the end of a batch.
- With a FIFO of 2 items, the model gives 2.92 cycles for each satellite-step.
- If `scan` gets II = 2 in synthesis, each maybe test uses 2 cycles. Then the model gives 5.48 cycles for each satellite-step (sample: 1 batch in 4). See risk R1.

### 11.2 Full job (29,018 LEO × 117 stations × 15 days, 1 s)

The full job has 3.76 × 10^10 satellite-steps: 29 × the 1-day job.

| Platform | Compute time | End-to-end | Basis |
|---|---|---|---|
| P1 Python golden (1 process) | ≈ 30 h | same | Measured: 0.25 s for each satellite-day |
| P2 Rust CPU, M4 Max 14 cores | ≈ 6.7 min | same | Measured 1-day time × 29 |
| P3 Metal, M4 Max 32-core GPU | ≈ 19 s | + file write | Measured 1-day time × 29 |
| P4 CUDA, RTX 3080 Ti | ≈ 6–16 s (**estimate**) | + file write | Assumption: about 1.2× to 3× the P3 rate. Measure in M5. |
| P5 ZCU104, 3 lanes, 250 MHz | ≈ 140 s (**estimate**) | + 20 s to 200 s | Cycle model: 3.76 × 10^10 × 2.82 / (3 × 250 × 10^6) |
| P5 ZCU104, 3 lanes, ≈ 187.5 MHz | ≈ 190 s (**estimate**) | + 20 s to 200 s | 187.5 MHz is the PS clock for a request of 200 MHz (section 9.3, step 9) |
| P5 ZCU104, 2 lanes, 250 MHz | ≈ 210 s (**estimate**) | + 20 s to 200 s | |
| P5 ZCU104, 2 lanes, ≈ 187.5 MHz | ≈ 285 s (**estimate**) | + 20 s to 200 s | |
| P5 ZCU104, 1 lane, 250 MHz | ≈ 425 s (**estimate**) | + 20 s to 200 s | |

Notes:

1. The number of lanes that fit is not known before M7. An estimate for one lane is 600 to 950 DSP at II = 1 in `pos`. This estimate is not from a synthesis report. The report of M7 gives the real number. II = 2 in `pos` needs about half of the multipliers and costs about 3 % more cycles (2.82 against 2.74). II = 3 gives 3.38 cycles.
2. The P5 end-to-end time adds the output write: 1.96 GB. A USB 3 SSD or an NFS share on 1 GbE needs about 20 s. An SD card at 10 MB to 30 MB each second needs 65 s to 200 s.
3. The P5 estimate does not include the host work of each call (table load into the kernel: about 0.2 million cycles, buffer sync, file write). The full job has about 1,500 to 2,000 calls. M8 measures this.
4. The time is proportional to X × Z. For Y ≤ 128 stations, the time is almost constant in Y. Each more group of 128 stations repeats the SGP4 work, thus the time is proportional to the number of groups.
5. The Space-Track catalog has debris and more eccentric orbits than the active catalog. The measured rates can be different for it.
6. `csv` for the full job writes about 245 million rows (about 19 GB) in about 5 min. If you do not need this file, do not run `csv` for the full job.

---

## 12. Risks

| ID | Risk | Sign | Action |
|---|---|---|---|
| R1 | A kernel loop does not get its target II (`pos` 2, `scan`, `bits`, `store` 1) | Synthesis report | For `scan`: II = 2 gives about 2 × the time. Read the path that the report shows for the loop, and make that path shorter. For the other loops: accept the II that the tool reports, and calculate the new time with section 11.2. Do not change the math. |
| R2 | One lane uses more than 40 % of the DSP or the LUT | Synthesis report | Set `pos` to II = 3 or 4 (one pragma). Use fewer lanes. |
| R3 | `tin` and `tmb` do not go to URAM. Cause 1: `ARRAY_RESHAPE` + `BIND_STORAGE` on the same array is not verified. Cause 2: an array with start values (a `static` array, or an array with an initializer) cannot go to URAM. | Synthesis report shows BRAM for `tin`, `tmb`, or a message about the initialization of a URAM | Cause 1: change `tin` and `tmb` to arrays of `ap_uint<128>` (one element for each cell) and remove the two `ARRAY_RESHAPE` pragmas. Cause 2: keep the two arrays local, not `static`, and with no initializer (as in the listing). |
| R4 | Timing is not met at 250 MHz | `bd.tcl` stops with `timing is not met` | Request 200 MHz (section 9.3, step 9). The PS then gives about 187.5 MHz. |
| R5 | The PYNQ register names are different | Printout of section 9.3, step 13 | Change the names in the `put()` calls. |
| R6 | MLX API change | Error in `metal.py` | Install `mlx==0.32.5`. |
| R7 | Windows TDR stops a CUDA launch | Display reset, run fails | Smaller launch block (section 9.2, note 3). |
| R8 | Old elements in the catalog | Check 4 of section 10.2 | Download a new catalog. |
| R9 | A cell table, a radius bound, or `tail` is not conservative for a new catalog (for example the Space-Track catalog with debris) | `cmp` against golden fails (M9, `full100`) | Write the audit scripts from the procedures of section 8.3 and run them on that catalog. Change a margin (1.42°, 30 km, 0.004 rad) only with audit data, and add a test. |
| R10 | A mask file uses a different azimuth convention | Passes at incorrect times | `test_golden` checks the convention of the tool against Skyfield. Check each new mask source with one known obstacle. |
| R11 | P4 is much slower than the estimate (for example a promotion to `double`) | M5: more than 2 s for the 1-day job | Make the PTX file (`nvcc -ptx svcuda.cu`) and search it for `f64`. If the kernel has `f64` operations, find the `double` expression in `core/sgp4vis.h`. |
| R12 | Vitis HLS does not accept a construct of the kernel or of the shared header (they were only compiled with clang) | Synthesis error | Correct the construct. Then do M6 again: the Mac C simulation must give the same output as before. |
| R13 | Co-simulation is too slow, or stops with a memory error | More than 1 hour, or an out-of-range access | Make a smaller job (`--every 2000 --days 0.002`). Check the `depth` values against the job (section 9.3, step 1). |
| R14 | Vivado 2024.1 has no ZCU104 board files | `bd.tcl` stops at `board_part` | Install the board files (section 5.2). |
| R15 | `settings64.bat` or `vitis-run` is at a different path | `ssh` command fails | Find the file: `ssh win 'dir /s /b C:\Xilinx\settings64.bat'`. |
| R16 | The contiguous memory of the board is too small | `allocate` error in `svfpga.py` | Use a smaller `cap` (for example 2^20) and `chunk` = 512. |
| R17 | Windows 10 is out of Microsoft support | A new driver or tool version refuses Windows 10 | Keep the versions of section 5.2. Do not update the tools during the project. |
| R18 | The C simulation of Vitis HLS has a stack that is too small. The top function has 0.5 MB of local arrays (`tin`, `tmb`). | `csim_design` stops with a segmentation fault before the first output | Add `-ldflags {-Wl,--stack,16777216}` to `csim_design` and `cosim_design` in `run_hls.tcl` (not verified). |

---

## 13. `AGENTS.md` for the new repository

```markdown
# Rules for coding agents

1. Read docs/PLAN.md before you change code. Do one milestone of its section 7 at a time.
2. All math is in core/sgp4vis.h. Do not copy math into another file.
3. Backends only compute. Parsing, sgp4init, time conversion, and tables are in py/sv/prep.py.
4. Do not change the binary contract (plan sections 3.4 and 3.5) without a plan update.
5. Keep the code short. Do not add a feature that the plan does not list (YAGNI).
6. Run all `python -m sv` and `pytest` commands in py/. All paths in these commands start with ../
7. Before a pull request, run: cd py && SV_CAT=../data/catalog.json uv run pytest -q
8. A backend is correct only if `python -m sv cmp OUTPUT GOLDEN` prints 'ok': True for a golden ref.npy.
9. Do not make a test easier to pass. Do not skip a test. If a test fails, find the cause.
10. Do not use fast-math compiler flags.
11. Do not commit data/, runs/, .cache/, credentials, bitstreams, or build folders.
12. Do not ask for, print, or store a password. The user types credentials (plan section 10.2).
13. Keep all caches in the repository folder: set UV_CACHE_DIR, CARGO_HOME, RUSTUP_HOME (plan section 5.1).
14. Write the measured numbers (time, passes, agreement) into the pull request.
15. If a command can run for more than 10 min, start it in the background with a log file. Then check for its output file.
```

---

## 14. References

The fact check of 2026-12-05 read the AMD and PYNQ pages through an automatic summary tool. Read the exact text of a page before you depend on it.

| ID | Source |
|---|---|
| S1 | Vallado, Crawford, Hujsak, Kelso, "Revisiting Spacetrack Report #3", AIAA 2006-6753. |
| S2 | python-sgp4 2.27, https://pypi.org/project/sgp4/ |
| S3 | Skyfield 1.55, `theta_GMST1982`, https://rhodesmill.org/skyfield/ |
| S4 | MLX custom Metal kernels, https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html |
| S5 | CUDA Toolkit release notes and Windows installation guide, https://docs.nvidia.com/cuda/ |
| S6 | CUDA math functions (ulp errors), https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html |
| S7 | Windows TDR registry keys, https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys |
| S8 | Vitis HLS user guide UG1399, release 2024.1 (pragmas, `m_axi` depth, `s_axilite` control register, `vitis-run`), https://docs.amd.com/r/2024.1-English/ug1399-vitis-hls |
| S9 | UG973, release 2024.1, supported operating systems (lists "Windows 10.0 22H2 Update"), https://docs.amd.com/r/2024.1-English/ug973-vivado-release-notes-install-license/Supported-Operating-Systems |
| S10 | UG973, release 2022.1 (lists Windows 10 only to 21H1), https://docs.amd.com/r/2022.1-English/ug973-vivado-release-notes-install-license/Supported-Operating-Systems |
| S11 | PYNQ boards and images, https://www.pynq.io/boards.html. Changelog (v3.1: "All overlays built with Vivado 2024.1"), https://pynq.readthedocs.io/en/latest/changelog.html |
| S12 | PYNQ ZCU104 setup (boot switches, network, login), https://pynq.readthedocs.io/en/latest/getting_started/zcu104_setup.html. `allocate`, https://pynq.readthedocs.io/en/latest/pynq_libraries/allocate.html |
| S13 | Zynq UltraScale+ overview DS891, https://www.amd.com/content/dam/xilinx/support/documents/data_sheets/ds891-zynq-ultrascale-plus-overview.pdf |
| S14 | CelesTrak GP data formats and usage policy, https://celestrak.org/NORAD/documentation/gp-data-formats.php, https://celestrak.org/usage-policy.php |
| S15 | Space-Track API documentation and user agreement, https://www.space-track.org/documentation |
| S16 | Brahe ground station data (MIT), commit `88fc718c`, https://github.com/duncaneddy/brahe/tree/88fc718c409fc424df4218694dab2478f6a39ab0/data/groundstations |
| S17 | SatNOGS Network API (data license: CC BY-SA), https://network.satnogs.org/api/stations/ |
| S18 | AWS Ground Station site masks (NDA), https://docs.aws.amazon.com/ground-station/latest/ug/site-masks.html |
| S19 | PVGIS horizon profile and API, https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/pvgis-tools/horizon-profile_en |
| S20 | Microsoft OpenSSH install, https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse |
| S21 | Apple M4 Max specifications, https://support.apple.com/en-us/121553 |
| S22 | RTX 3080 Ti specifications, https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/ |

---

## 15. Changes from `REPORT.md`

`REPORT.md` is the research report. Its numbers are estimates from before the code existed. Where the report and this plan are different, this plan is correct.

| Topic | `REPORT.md` | This plan | Reason |
|---|---|---|---|
| Boards | ZCU104, KV260, PYNQ-Z2, and a cluster | ZCU104 only | User scope. Measure one board first. |
| ZCU104 time for the full job, 1 s step | ≈ 68 s compute (≈ 90 s with masks) | ≈ 140–285 s compute (estimate) | The report assumed 2 SGP4 lanes at II = 1 and 300 MHz with 234 parallel testers. The cycle model of this plan gives 2.82 cycles for each satellite-step, and the DSP estimate permits 2 or 3 lanes at ≈ 187.5 MHz or 250 MHz. |
| Visibility logic in the PL | 117 to 234 parallel horizon testers | Cell tables + 1 mask test unit in each lane | Tables in URAM use almost no DSP. Only about 2.35 tests are necessary for each step. |
| Time grid | 10 s grid + Newton refinement to ≈ 1 ms (recommended) | Fixed 1 s step, no refinement | User decision. AOS and LOS are exact to 1 step. |
| Output records | 3 events for each pass (rise, culmination, set), 10 ms time units, ≈ 8 GB | 1 record for each pass (AOS step + duration), ≈ 1.96 GB | The user asked for pass times only. |
| Number of passes | ≈ 3.3 × 10^8 at a 0° horizon | ≈ 2.45 × 10^8 at the default 5° mask | Measured: 8.47 million passes for each day with 15,021 satellites. |
| M4 Max GPU | 40-core GPU, ≈ 33 s (estimate) | 32-core GPU (the test Mac), ≈ 19 s (measured 1-day time × 29) | Measurement. |
| M4 Max CPU, 14 cores | ≈ 23 min (Skyfield + refinement, estimate) | ≈ 6.7 min (Rust + shared core, measured 1-day time × 29) | Measurement, and a different method. |
| One-core Python baseline | Skyfield `find_events`: ≈ 9.2 h | P1 numpy golden at each 1 s step: ≈ 30 h | P1 is a dense reference, not an event finder. |
| Kepler solver | Fixed passes + "not converged" flag. The PS calculates flagged points again. | 5 fixed Newton passes, no flag | Measured error of the full float32 path (section 0.2). The tests found no case that needs the flag. |
| Precision | Target: position error ≤ 1–2 m | Median 1.3 m, p99.9 34 m, rare cases to about 170 m | Measured. Sufficient for ±1 step at 1 s. |
| SGP4 error 2 | `nm ≤ 0` | Drag factor ≤ 0, or mean apogee below the ground (section 3.7.1) | Without this rule, python-sgp4 and the core return positions with no meaning after decay. |
| Host on the board | Python prototype, then a Rust host | Python (PYNQ) only | YAGNI. The host only starts calls and writes blocks. |
| Tool versions | UG1399 2022.2 references | Vitis / Vivado 2024.1 + PYNQ v3.1 | Windows 10 22H2 support and the PYNQ image version (section 3.9). |
| Record for the PL | Sketch in report §4.2 | `Rec` of section 3.4 (168 B) | Tested contract. |
