# SGP4 + TLE Hardware Acceleration on Zynq (ZCU104 · KV260 · PYNQ-Z2)

Research and implementation plan · 2026-12-05

> **Status.** This document is a research and design plan. We did not compile code. We did not run code on hardware.
> All code blocks are sketches that explain the design.
> All FPGA throughput, resource, and power numbers are **estimates**. Each estimate shows its assumptions.
> A web fact has a reference `[Rn]`. We mark a fact that we could not verify as **(unverified)**.
>
> **Writing standard.** This text uses the structure rules of ASD-STE100 (short sentences, active voice, one term for each concept).
> It is not certified. Full vocabulary compliance needs the official dictionary at https://www.asd-ste100.org.
>
> **Implementation plan.** The plan for all 5 platforms (Python CPU, Rust CPU, Metal, CUDA, ZCU104), with tested code, is in [`impl/IMPLEMENTATION_PLAN.md`](impl/IMPLEMENTATION_PLAN.md).

### Terms used in this document

| Term | Meaning |
|---|---|
| Propagation | One SGP4 calculation: time since TLE epoch → position `r` and velocity `v` |
| Point | One (satellite, time) pair. One point needs one propagation. |
| Init | `sgp4init`: the calculation of the constants for one satellite from one TLE. It occurs one time for each TLE. |
| PS | The ARM processor system on the Zynq chip |
| PL | The programmable logic (FPGA fabric) on the Zynq chip |
| Lane | One full SGP4 pipeline in the PL. One lane gives one point in each clock cycle (II = 1). |
| Verify | Compare a result with the golden reference (`python-sgp4`) |
| prop/s | Propagations per second |

---

## 0. Summary

> **Superseded by the implementation plan.** [`impl/IMPLEMENTATION_PLAN.md`](impl/IMPLEMENTATION_PLAN.md) has tested code and measured numbers.
> Where this report and the plan are different, the plan is correct. Plan section 15 lists the differences.
> Examples: the ZCU104 estimate for the 1 s job is ≈ 150–300 s (not ≈ 68 s), and the output is ≈ 1.96 GB of pass records (not ≈ 8 GB of events).

| Item | Result |
|---|---|
| Work for the PL | The SGP4 **propagation**. The init stays on the PS. |
| Why an FPGA is a good fit | Each point is independent. Near-earth propagation has no state between points. One point is about 210 flops and about 18 sin/cos. After we unroll the Kepler solver, the datapath has no loops. |
| Key design decisions | (1) A pipeline with no branches and II = 1. (2) Mixed precision: the secular angles use float64 or 64-bit fixed point. All other calculations use float32. (3) A Kepler solver with a fixed number of passes. (4) The PS calculates the deep-space (SDP4) objects. (5) The board reduces the results, because output bandwidth is the real limit. |
| Estimated peak (compute) | **ZCU104 ≈ 1.2 G prop/s · KV260 ≈ 500 M prop/s · PYNQ-Z2 ≈ 30 M prop/s** (see §9) |
| Estimated speed-up | Against the ARM CPU on the same board: **≈ 400× (ZCU104), ≈ 250× (KV260), ≈ 100× (Z2)**. Against one x86 core with `python-sgp4`: ≈ 170× (KV260). Against an A100 GPU with JAX, the FPGA is **slower** (≈ 0.2×), but it gives about 5–8× more prop/s for each watt. Against a hand-tuned fused CUDA kernel, the FPGA energy advantage is only ≈ 1–2× (§10.7). |
| GPU alternative (§10) | A fused GPU kernel (propagation + visibility + event output) does the 1 s job in **≈ 7–8 s on an RTX 4090** and in **≈ 33 s on the M4 Max GPU** (estimates). The ZCU104 needs ≈ 68 s. **A desktop GPU is ≈ 10× faster. The FPGA wins only for low power, edge use, and fixed latency.** |
| Precision target | The position error must be 1–2 m or less, compared with the float64 Vallado code. The TLE model error is about 1 km at 6 h and about 38 km at 7 days [R14]. Thus the arithmetic error is about 1000× smaller than the model error. |
| Example job (§9.5) | 29,018 LEO objects × 117 ground stations × 15 days, all pass events. **Skyfield `find_events`: ≈ 9.2 h on 1 core (measured rate). ZCU104: ≈ 12 s of compute (estimate).** The 1 GbE link for the 8 GB of results then needs ≈ 70 s. |
| Variants (§9.6–§9.8) | 1 s grid: ZCU104 ≈ 68 s, against ≈ 23 min on 14 M4 Max cores. With a 360° horizon mask: ≈ 90 s, against ≈ 40–60 min (all estimates). A 1 s billing precision does not need a 1 s grid, because the refinement step gives ≈ 1 ms. |
| Input data (§3.1) | CelesTrak gives 15,021 active LEO TLEs. 1,107 active LEO satellites have **no TLE** (catalog number > 99999). **Thus the system must read OMM, not only TLE.** |
| Largest risk | Output bandwidth. 500 M prop/s × 24 B = 12 GB/s. A 1 GbE link between boards carries only about 5 M positions/s. **Thus the board must do the screening, visibility, or event work. The board must send only the events.** |

---

## 1. Scope and method

### 1.1 Input repositories

| Repo | Contents | Use in this study |
|---|---|---|
| `/Volumes/MAC_STUDIO_EXTERNAL/Github/sgp4` | dnwrnr **libsgp4** (C++, a class-based port of STR#3 / Vallado) | Algorithm structure, init and propagation split, operation count |
| `/Volumes/MAC_STUDIO_EXTERNAL/Github/python-skyfield` | **Skyfield**. It wraps the `sgp4` package by Brandon Rhodes (the official Vallado C++ code). | Integration point, time handling, frames, accuracy tests |
| `sgp4` 2.27 from PyPI (installed for a short time, then removed) | Vallado reference `propagation.py` | The exact reference math for the kernel (§4) |

### 1.2 Process ("kuzar method")

1. Two Sonnet agents read the code. One agent read libsgp4. One agent read Skyfield.
2. Six Haiku agents did web research on these topics:
   - FPGA and GPU SGP4 papers
   - KV260 and PYNQ facts
   - Vitis HLS floating-point cost
   - The SGP4 specification and the catalog size
   - Rust and UIO drivers
   - FPGA and GPU efficiency
3. Later, more Haiku agents did research on the catalog data, the ground stations, and the GPU alternative (§3.1, §3.2, §10).
4. Opus wrote this document. Opus did the synthesis, the architecture, and the estimates.
5. At your request, we kept no implementation code.

### 1.3 Prior art

- **We found no published FPGA SGP4 implementation.** A Politecnico di Milano thesis describes FPGA orbit propagation with Vitis HLS. It reports a "76 % gain" [R1]. We could not open the thesis (HTTP 403). Thus we do not know its propagator or its board. **(unverified)**
- **GPU:** `jaxsgp4` (arXiv 2603.27830, March 2026) calculates 9,341 Starlink satellites × 1,000 steps in about 3.8 ms on an A100. That is about **2.5 × 10⁹ prop/s**. The authors report 1500–1592× over serial C++ [R2].
  - The FP32 mode of `jaxsgp4` has a quantization error of about 0.7 m.
  - But its median error increases to less than 1 km over 2 weeks. The cause is that the secular terms are in FP32.
  - **Our mixed-precision design prevents this increase (§4.3).**
- **CPU:** `astroz` gives these numbers (self-reported) [R3]:
  - `python-sgp4` `SatrecArray`: ≈ 3 M prop/s on one thread.
  - The `astroz` AVX-512 code: 37.7 M prop/s on one thread and 303 M prop/s on 16 threads (Ryzen 7 7840U).
- The Rust `sgp4` crate has about the same speed as the Vallado C++ code [R4].
- **dSGP4** (PyTorch, differentiable) gives ≈ 35–40 M prop/s on a V100 **(estimate from their table)** [R5].

Thus an FPGA SGP4 kernel is a **new design**. The FPGA does not give more raw throughput than a datacenter GPU. The FPGA gives these advantages:
- Better energy efficiency
- Fixed latency
- Use on edge systems and on satellites

---

## 2. What the code does

### 2.1 libsgp4 (C++): data flow

```
TLE text ──Tle::Initialise (Tle.cpp:145)──► OrbitalElements (OrbitalElements.cpp:27)
          (Kozai→Brouwer mean-motion recovery :61-79)
        ──SGP4::Initialise (SGP4.cpp:65)──► CommonConstants + NearSpaceConstants | DeepSpaceConstants
        ──FindPosition(tsince)  (SGP4.cpp:255)
             ├─ FindPositionSGP4 (:476)   near-earth, period < 225 min
             └─ FindPositionSDP4 (:291)   deep-space, + DeepSpaceSecular/Periodics + resonance integrator
        ──CalculateFinalPositionVelocity (:609)  (Kepler solve + short-period terms, stateless)
        ──► Eci (TEME, km, km/s)
```

- **Init (one time for each satellite):** the init makes about 30 constants (`CommonConstants` SGP4.h:51-68, `NearSpaceConstants` :70-83). Deep space adds 47 more constants (:85-156).
- **Propagation:** only `tsince` (minutes) changes. The near-earth path has **no state**.
- **Deep space has state.**
  - The resonance integrator (SGP4.cpp:1518-1614) uses steps of 720 min.
  - It does `floor(|t|/720)+1` passes. Each pass has 10 sin and 10 cos.
  - The integrator keeps its state in `mutable` members. Thus the function is not re-entrant.
- **Kepler solver (:672-719):** it does a maximum of 10 passes, with a tolerance of 1e-12. It uses a second-order Newton step. Vallado 2006+ uses a plain Newton step with a ±0.95 limit.
- The constants are WGS-72: μ = 398600.8, R = 6378.135 km, J2 = 1.082616e-3, `xke` = 0.0743669161.

### 2.2 Vallado reference (`python-sgp4` → `propagation.py:sgp4()`)

Skyfield uses this version. Thus we use it as the **golden reference**. The near-earth path has these steps:

1. **Secular update (needs high precision):** `xmdf = mo + mdot·t`, `argpdf`, `nodedf`, and the drag polynomials `tempa = 1 − cc1·t − d2·t² − d3·t³ − d4·t⁴` and `templ = t2cof·t² + t3cof·t³ + t⁴(t4cof + t·t5cof)`.
2. `am = (xke/no)^(2/3)·tempa²`, `nm = xke/am^1.5`, `em = ecco − tempe`. This step can give error codes 1 and 2.
3. **mod 2π** of the node, the argument of perigee, and the mean longitude.
4. Long-period terms (`axnl`, `aynl`, `xl`).
5. **Kepler:** the loop runs `while |tem5| ≥ 1e-12 and ktr ≤ 10`. It uses a Newton step with a limit of ±0.95.
6. Short-period terms (`sqrt` ×3, `atan2` ×1), then the orientation vectors (`sincos` ×3), then r and v.
7. Error code 4 is `pl < 0`. Error code 6 is `mrt < 1` (decayed).

### 2.3 Skyfield integration facts

- `EarthSatellite.__init__` calls `Satrec.twoline2rv` (`skyfield/sgp4lib.py:97`). This call uses WGS72 and opsmode `'i'`.
- **The only propagation seam** is `_position_and_velocity_TEME_km(self, t)` (`sgp4lib.py:169-188`).
  - For time arrays, it calls `sat.sgp4_array(jd, fraction)`.
  - For one time, it calls `sat.sgp4(jd, fraction)`.
- Skyfield gives time as a **two-part Julian date** (`t.whole` + UTC fraction).
  - One float64 JD has a resolution of about 40 µs. This gives about 0.3 m of along-track error.
  - **Thus the host must calculate `tsince` from the two-part JD in float64.**
- After the propagation, `TEME.rotation_at(t)` (`sgp4lib.py:316`) gives `rot_z(GMST82 − GAST)·M`.
  - The most expensive part is the IAU2000A nutation.
  - Skyfield calculates it **one time for each time point**. All satellites share it. Thus the PS can continue to do this work.
- `find_events` (`sgp4lib.py:258`) does not calculate the nutation. For TEME→ITRS, it uses only `rot_z(−GMST82)`. This calculation is small, and the PL can do it.
- Skyfield uses a Python loop over the satellites. It does not use `SatrecArray`. A batch API is the first software improvement, before the FPGA.
- **Accuracy tests:** `test_appendix_c_satellite` (`skyfield/tests/test_earth_satellites.py:101-121`) needs **1e-8 km** (10 µm).
  - A float32 datapath **cannot** pass this test.
  - Thus we plan a float64 "verification bitstream" (§4.3).

---

## 3. Workload analysis

| Quantity | Near-earth SGP4 (each point) | Source |
|---|---|---|
| Multiplications / additions | ≈ 135 / ≈ 75 | libsgp4 hand count |
| Divisions | ≈ 10 that depend on data | same |
| sqrt / atan2 | 3–4 / 1 (Vallado) | same |
| sin/cos | ≈ 18 (≈ 4–5 Kepler passes + ≈ 8 fixed + 2 drag) | same |
| State between time points | **none** | SGP4.cpp:476-803 |
| Constants for each satellite | ≈ 34 float64 values (272 B) | §4.2 |
| Output | r, v → 6 × float32 = 24 B (or 12 B for r only) | — |

**Catalog size** (November 2026, secondary sources): there are about 17,000 active satellites (about 11,000 are Starlink). There are about 35,000 catalogued objects [R6][R7].

| Workload | Points | Notes |
|---|---|---|
| Full catalog, 1 day, 60 s step | 35,000 × 1,440 = **5.0 × 10⁷** | Daily ephemeris |
| Full catalog, 7 days, 10 s step | 35,000 × 60,480 = **2.1 × 10⁹** | Conjunction screening grid |
| All-vs-all pairs | ≈ 6 × 10⁸ pairs **for each time step** | A pre-filter is necessary (apogee/perigee, spatial hash) [R8] |

**Deep-space share:** an object with a period of 225 min or more uses the deep-space path. Examples are GEO, GNSS, Molniya, and GTO objects.
- Measured share (§3.1): 14.2 % of all on-orbit objects, and 4.9 % of the active TLEs.
- **LEO objects use only the near-earth path.** For a LEO-only job, the PS has no deep-space work.
- The PS calculates the deep-space objects (§4.7).

### 3.1 Measured catalog data (CelesTrak, 2026-12-05)

We downloaded `active` (TLE format) and `satcat.csv` from CelesTrak on 2026-12-05 and counted the records [R27].
LEO in this document means mean motion ≥ 11.25 rev/day (period ≤ 128 min) and eccentricity < 0.25.

| Item | Count |
|---|---|
| TLE sets in the `active` group | 15,800 |
| LEO TLE sets in the `active` group | **15,021** (95.1 %) |
| LEO Starlink / LEO other | 10,572 / 4,449 |
| SATCAT entries (all, highest catalog number 101,576) | 71,518 |
| On-orbit objects | 35,320 |
| On-orbit objects with elements | 34,402 (918 have no elements, status `NEA`) |
| **On-orbit LEO objects with elements** | **29,018** (84.4 %) |
| LEO payloads / debris / rocket bodies / unknown | 17,827 / 10,152 / 1,032 / 7 |
| LEO objects with apogee < 2,000 km (alternative LEO definition) | 28,638 |
| Active LEO payloads | 16,133 |
| Active LEO payloads with catalog number > 99999 | **1,107** (no TLE available) |
| Active LEO payloads by owner (top 5) | US 12,485, PRC 1,479, UK 690, CIS 308, JPN 108 |

Findings:
- The 5-digit catalog numbers ran out on 2026-07-11. **The TLE format cannot hold a catalog number above 99999** [R27][R28].
  - CelesTrak does not use Alpha-5. It recommends OMM (XML, KVN, JSON, CSV).
  - Our `active` TLE file has 0 objects with a catalog number above 99999.
  - **Thus the input stage must read OMM.** `python-sgp4` has `sgp4.omm`. Skyfield has `EarthSatellite.from_omm`. The packed record for the PL does not change.
- CelesTrak gives only groups and single-object queries. It has no download for all on-orbit objects.
  - The `active` group has only 15,021 of the 29,018 LEO objects. The debris and the rocket bodies are not in it.
  - **To get all 29,018 LEO objects, use Space-Track** (account necessary) [R28].
- Data-source rules (obey them, or the source blocks your IP address or account):

| Source | Rule |
|---|---|
| CelesTrak [R27] | The data updates every 2 hours. Download each group one time for each update. A second download before the next update gets HTTP 403. More than 50 HTTP errors in 2 hours causes a firewall block. Do not download `starlink` and `active` together, because `starlink` is a subset of `active`. |
| Space-Track [R28] | Fewer than 30 requests each minute and 300 requests each hour. Download the `gp` class one time each hour, at a random minute. Recommended filter: `decay_date/null-val/epoch/>now-10`. TLE/3LE is available only for catalog numbers below 100,000. OMM is available for all objects. |

### 3.2 Ground station data

No official public count of all ground stations exists. A paid market report (Novaspace) gives about 16,000 ground stations, with no stated method [R29].
Commercial providers almost never publish their site coordinates. AWS publishes a site list, but only with region names [R30].

**Open datasets with coordinates (downloaded and counted on 2026-12-05):**

| Dataset | Records | Coordinates | Type | License |
|---|---|---|---|---|
| **Brahe** GeoJSON [R31]: KSAT 36, Leaf Space 18, AWS 12, ATLAS 11, SSC 10, Viasat 9 | **96** | All records | Commercial GSaaS | Brahe repo license |
| Brahe GeoJSON: NASA NEN 18, NASA DSN 3 | 21 | All records | Government | same |
| **Starlink gateways** (Hugging Face, daily update) [R32] | **303** (250 operational, 53 planned) | All records | Constellation gateways | CC-BY-4.0 |
| **SatNOGS** network API [R33] | **4,616** (315 online, 50 testing, 4,251 offline) | All records | Amateur, open source (not commercial) | CC BY-SA |

Notes:
- Some Brahe records are old. Brahe has 12 AWS sites. AWS removed the Seoul site in June 2026 and now lists 11 sites [R30].
- The local files are in `data/groundstations/` and `data/satnogs_stations.json`.

**Survey of commercial providers (secondary sources, the counts conflict):**

| Provider | Sites | Antennas |
|---|---|---|
| KSAT | ≈ 28 locations | > 300 |
| Leaf Space | ≈ 19 locations | ≈ 36–40 |
| ATLAS Space Operations | ≈ 29 (2023) | — |
| SSC | 11 own + 10 partner | — |
| AWS Ground Station | 11 | — |
| RBC Signals | — | > 80 |
| Microsoft Azure Orbital | Closed in December 2024 | — |

**Other sources of coordinates (not downloaded):**
- FCC ICFS (US licenses): free. The records include the antenna GPS coordinates. The Amazon Kuiper gateway filings are in this database [R34].
- ITU Space Explorer: you can view the data online free of charge. A bulk export needs a subscription [R35].
- ISED (Canada) and ACMA (Australia) licence extracts: we did not verify whether they include earth stations.
- OpenStreetMap tags `man_made=satellite_dish` and `building=ground_station`: we did not verify the counts.

---

## 4. Hardware architecture

### 4.1 PS / PL partition

```
             ┌────────────────────────── PS (ARM) ───────────────────────────┐
 TLE/OMM ──► │ parse → sgp4init (Vallado C++) → pack Rec[34] per satellite    │
             │ classify: near-earth → PL list, deep-space → PS worker threads  │
             │ time grid: tsince0 per sat from split JD (double)               │
             └──────────────┬───────────────────────────────▲─────────────────┘
                AXI HP/HPC  │ records (DDR)                 │ results / events (DDR)
             ┌──────────────▼───────────────────────────────┴─────────────────┐
             │ PL: read_recs ─► [lane 0..L-1: SGP4 pipeline II=1] ─► reduce?  │
             │                   ─► write_out (burst m_axi)                    │
             └─────────────────────────────────────────────────────────────────┘
```

- The init uses about 1 µs of CPU time for each TLE.
  - The init occurs one time for each catalog update. Space-Track gives 2–3 updates each day [R9].
  - Thus the PS load from the init is almost zero.
- The PL loop is `for sat: for k in 0..nstep-1: t = t0[sat] + k·dt`.
  - **The satellite loop is the outer loop. The time loop is the inner loop.**
  - Thus one 272 B record gives `nstep` outputs, and the input bandwidth is very small.

### 4.2 Packed record (one record for each satellite)

The field order follows the reference math. The PS does two calculations during the init:
- It multiplies `bstar` into `cc4` and `cc5`.
- It calculates `ao = (xke/no)^(2/3)`.

Thus the PL needs **no `pow`**, because `nm = xke/am^1.5 = no/tempa³`.

```
MO MDOT ARGPO ARGPDOT NODEO NODEDOT NODECF CC1 BC4(=bstar·cc4) BC5(=bstar·cc5)
T2COF T3COF T4COF T5COF OMGCOF ETA XMCOF DELMO D2 D3 D4 SINMAO NO AO ECCO
INCLO SINIO COSIO AYCOF XLCOF CON41 X1MTH2 X7THM1 T0          (34 × float64)
```

**Branch removal:**
- If `isimp == 1` (perigee < 220 km), the host writes `OMGCOF = XMCOF = D2 = D3 = D4 = BC5 = T3COF = T4COF = T5COF = 0`.
- Then the full-model formula gives the simple-model result. Thus the PL needs **no `if`**.
- All these fields are public `Satrec` attributes in `python-sgp4`. The packing code is about 10 lines of Python.

### 4.3 Precision strategy (the most important part)

**The problem:** `mo + mdot·t` increases to hundreds or thousands of radians after some days.
- In float32, the ulp at 600 rad is about 6e-5 rad. This gives about **400 m of along-track error**.
- This is the cause of the km-per-week error increase in the FP32 mode of `jaxsgp4` [R2].
- The libsgp4 agent found that "single precision will not work". This is correct **only if the secular stage uses float32**.

**Our design: a datapath with two precision stages.**

| Stage | Precision | Operations |
|---|---|---|
| A. Secular terms + drag polynomial + wrap to [0, 2π) | **float64** (mode A) or **64-bit fixed-point "turns"** (mode B) | ≈ 25 dmul, ≈ 20 dadd, 3 wraps |
| B. Long-period terms, Kepler, short-period terms, orientation, r/v | **float32** | ≈ 100 fmul, ≈ 60 fadd, 7 fdiv, 3 fsqrt, 1 atan2, ≈ 11 sincos |

After stage A, all angles are in [0, 2π).
- In this range, float32 gives about 2.4e-7 rad. That is **≈ 1.7 m at 7,000 km**.
- The position quantization is about 0.5 m.
- This target is about 1000× smaller than the TLE error.

**Mode B (uniform time grid, the most efficient mode):**
- The PS stores the three linear angles as unsigned 64-bit **binary angles** (1 unit = 2π/2⁶⁴).
- `angle[k+1] = angle[k] + rate·dt` is then **one 64-bit integer addition**. It uses 1 cycle, II = 1, and **no DSP**.
- **The mod 2π operation is free**, because the integer overflow does it.
- The accumulated error is k × 2⁻⁶⁴ turns. This error is very small, also for 10⁶ steps.
- Only the small drag polynomial (`t²…t⁵`) stays in float64. The PL calculates it directly from `t` (≈ 8 dmul).
- Do **not** use forward differences for the degree-5 terms. The rounding error increases as k⁵ and becomes too large.

**Verification bitstream:**
- Build the same kernel with `F = double`. This build has fewer lanes.
- It gives the Vallado result to about 1e-9 km.
- Use it to run the Skyfield 1e-8 km tests and the `SGP4-VER.TLE` suite on the hardware.

### 4.4 Kepler solver in hardware

- Use the Vallado Newton step with the ±0.95 limit, because it gives the same results as the reference.
- Unroll a **fixed number of passes (KITER)**. Do not use an early exit.
- Each pass needs 1 sincos, about 6 fmul, and 1 fdiv.
- In float32, KITER = 5 is the expected minimum for a low eccentricity.
- Near-earth orbits can have an eccentricity of up to about 0.3–0.4.
  - Thus run a **KITER sweep from 3 to 8 over the full catalog** in the C simulation.
  - Use the smallest KITER that gives an error of less than 0.1 m.
- Output a **"not converged" flag** if the last `|tem5|` is more than 1e-6.
  - The PS calculates these rare points again in float64.
  - Thus the correct result never depends on KITER.

### 4.5 Error handling

The pipeline calculates the error flags in parallel:

| Condition | Error code |
|---|---|
| `em ∉ [-0.001, 1)` | 1 |
| `nm ≤ 0` | 2 |
| `pl < 0` | 4 |
| `mrt < 1` | 6 |

- The pipeline writes the code into the output word.
- For codes 1–4, the host writes NaN, as `python-sgp4` does [R10].
- Thus the Skyfield error messages stay the same.

### 4.6 HLS structure, interfaces, and pragmas

- The top function uses `DATAFLOW` with four tasks:
  1. `read_recs`: m_axi burst → `hls::stream<Rec>`.
  2. `propagate`: a flattened satellite × step loop with `PIPELINE II=1`. It reads a new record when `k == 0`.
  3. `reduce`: optional.
  4. `write_out`: m_axi burst.
- The `m_axi` bundles are `gmem0` for the records and `gmem1` for the output. Use `max_write_burst_length=256`.
- The control and the scalar arguments use `s_axilite` (`ap_ctrl_hs`). The register map is as follows [R11]:
  - 0x00: control (bit 0 `ap_start`, bit 1 `ap_done`, bit 2 `ap_idle`).
  - 0x04, 0x08, 0x0C: interrupt registers.
  - 0x10 and higher: arguments.
- **Read the exact offsets from the generated file `x<kernel>_hw.h`.**
- **Multiple lanes:** use L instances of `propagate`.
  - Each lane calculates the satellites with `s ≡ lane (mod L)`.
  - Each lane has its own write port. On ZU+, HP0–HP3 are separate ports.
- Floating-point operator cost on ZU+ (PG060, `xczu9eg -1`) [R12]:

| Operator | DSP (full) | DSP (medium) | LUT with no DSP |
|---|---|---|---|
| fmul | 2 | 1 | 574 |
| fadd | 2 | 1 | 348 |
| dmul | 7 | 6 | 2,232 |
| dadd | 3 | – | 653 |
| fdiv | 0 | – | 787 LUT / 1,376 FF |
| ddiv | 0 | – | 3,245 LUT |
| sin/cos/atan2 (`hls_math`) | **Not published. Get the cost from the `csynth` reports.** | | |

### 4.7 Deep space (SDP4) options

| Option | Cost | When to use |
|---|---|---|
| **D1. PS worker threads (Vallado C++)** | No PL resources. The 4 × A53 cores calculate the small deep-space share. | **Default (phase 1)** |
| D2. PL kernel + **precomputed resonance table** | The PS integrates `(xli, xni)` at t = k·720 min, one time for each satellite. The PL does one partial step with a fixed limit for each point. | When the deep-space volume is large (for example, GEO belt studies) |
| D3. Full PL SDP4 | +≈ 10 sincos, +≈ 60 mul, plus the Lyddane branch | Not recommended |

### 4.8 Output bandwidth: the real bottleneck

| Board | Compute (estimate) | Raw r+v output (24 B) | Memory load | Network output |
|---|---|---|---|---|
| PYNQ-Z2 | 30 M/s | 0.7 GB/s | DDR3 32-bit can do it | 1 GbE ≈ 5 M points/s |
| KV260 | 500 M/s | 12 GB/s | **Too much** for one PL write path | 1 GbE |
| ZCU104 | 1.2 G/s | 29 GB/s | **Too much** | 1 GbE |

Thus use one of these methods:
1. Write **only r** (12 B). Or write a quantized delta format.
2. **Better:** put a consumer in the PL next to the propagator. Then only small results go out of the chip. Examples:
   - **Conjunction pre-filter:** put each r into a voxel (for example, 10 km cells). Send (cell, sat) only for occupied cells. The PS joins the adjacent cells.
   - **Pass prediction and visibility:** TEME→ITRS is `rot_z(−GMST82(t))`. This needs one sincos **for each time step**, and all lanes use it. Then calculate the elevation sign for each of G ground sites. Send only the AOS/LOS events.
   - **Coverage and statistics:** histograms and minimum-distance accumulators.

---

## 5. Board plans

### 5.1 Board facts

| | **ZCU104** | **KV260** (K26 SOM) | **PYNQ-Z2** |
|---|---|---|---|
| Device | XCZU7EV-2 [R13] | XCK26 (≈ ZU5EV) | XC7Z020-1 (Zynq-7000) **(vendor datasheet, verify)** |
| PS | 4 × A53 ≈ 1.2 GHz **(verify)** | 4 × A53, maximum 1.5 GHz [R15] | 2 × Cortex-A9 650 MHz **(verify)** |
| LUT / FF | ≈ 230,400 / 460,800 **(verify)** | 117,120 / 234,240 [R15] | 53,200 / 106,400 **(verify)** |
| DSP | ≈ **1,728** **(verify)** | **1,248** DSP48E2 [R15] | 220 DSP48E1 **(verify)** |
| BRAM / URAM | ≈ 312 / 96 **(verify)** | 144 / 64 [R15] | 140 / 0 **(verify)** |
| DRAM | PS DDR4 **(verify)** | 4 GB DDR4 64-bit [R15] | 512 MB DDR3 **(verify)** |
| Vivado part | `xczu7ev-ffvc1156-2-e` | `xck26-sfvc784-2LV-c` **(verify)** | `xc7z020clg400-1` |
| PYNQ | Official PYNQ image **(verify the version)** | **Kria-PYNQ** `install.sh -b KV260` on Ubuntu 22.04 [R16] | Official PYNQ image |
| Power | ≈ 20–30 W **(estimate)** | 15 W thermal maximum. ≈ 15 W at the wall under load (one review) [R17] | ≈ 2–5 W **(estimate)** |
| Role in the plan | **First board and main throughput node** | **Second board and main efficient node** | **Last board. Canary and regression node.** |

### 5.2 Order of the boards

Start with the ZCU104. Then use the KV260. Use the PYNQ-Z2 last. The reasons are as follows:

1. **The ZCU104 has the most resources.** The first design (1 lane) fits easily. Thus you can learn the design without a fight for space.
2. **The KV260 uses the same chip family (Zynq UltraScale+).** The same HLS IP moves to the KV260 with almost no change. The KV260 has fewer resources. Thus it gets fewer lanes.
3. **The ZCU104 has an official PYNQ SD card image.** You write the image to the card and start. The KV260 needs Ubuntu, then the Kria-PYNQ install, then `xmutil`.
4. **The PYNQ-Z2 is too small (220 DSP) for one full lane.** It needs a different, "folded" design (II = 4). This work does not move to the other boards.

### 5.3 Lane budget (estimate)

A **"balanced" lane in mode B** uses these assumptions:
- fmul medium (1 DSP), fadd full (2 DSP).
- Each sincos uses 8 DSP and 1.5 k LUT (our estimate).
- The drag polynomial uses about 8 dmul.

| For each lane | DSP | LUT | FF |
|---|---|---|---|
| float32 stage | ≈ 100 (fmul) + 120 (fadd) + 90 (sincos ×11) + ≈ 10 (atan2/sqrt) ≈ **320** | ≈ 30 k | ≈ 50 k |
| float64 drag + 64-bit angle stage | ≈ 8 × 7 + 6 × 3 ≈ **75** | ≈ 5 k | ≈ 8 k |
| **Total for each lane** | **≈ 400** | **≈ 35 k** | **≈ 60 k** |

| Board | Lanes (DSP limit) | Lanes (LUT ≤ 70 % for routing) | **Plan** | Clock target | **Peak** |
|---|---|---|---|---|---|
| ZCU104 | 4 | 4 | **4 lanes** | 300 MHz | **≈ 1.2 G prop/s** |
| KV260 | 3 | 2 | **2 lanes** (3 lanes is a stretch goal, with LUT-based fadd) | 250 MHz | **≈ 500 M prop/s** |
| PYNQ-Z2 | 0.5 | 1 | **1 lane, folded to II = 4.** HLS shares the operators (≈ 100 DSP, 20 k LUT). Use CORDIC or LUT-based trig to use fewer DSPs. | 125 MHz | **≈ 31 M prop/s** |

All numbers in these tables are **estimates**. Milestone M2 replaces them with `csynth` and post-route numbers.

### 5.4 Vivado block design (the same pattern on all three boards)

| | Zynq UltraScale+ (ZCU104, KV260) | Zynq-7000 (Z2) |
|---|---|---|
| PS IP | `zynq_ultra_ps_e` + board preset | `processing_system7` + board preset |
| Control | `M_AXI_HPM0_FPD` → SmartConnect → `s_axi_control` | `M_AXI_GP0` → AXI interconnect → `s_axi_control` |
| Data | `S_AXI_HP0..3_FPD` (128-bit), or `S_AXI_HPC0/1` for I/O coherency through the CCI-400 [R18] | `S_AXI_HP0..3` (64-bit) |
| Clock | `pl_clk0` = 300 / 250 MHz | `FCLK_CLK0` = 125 MHz |
| Interrupt | `pl_ps_irq0` | `IRQ_F2P` |

Start with a non-coherent HP port and uncached or flushed buffers. If the profile shows a large cache flush time, change to an HPC (coherent) port.

---

## 6. Software stack

### 6.1 Phase 1: Python + PYNQ prototype (all three boards)

1. Call `Satrec.twoline2rv` for each TLE.
2. Read `method`. Pack the near-earth records (§4.2) into `pynq.allocate((n, 34), 'f8')`.
3. Calculate `T0[sat] = (jd0 − jdsatepoch)·1440 + (fr0 − jdsatepochF)·1440` **in float64, from the two-part JD** (§2.3).
4. Write the buffer physical addresses, `nsat`, `nstep`, and `dt` to the registers.
5. Set `ap_start`. Wait for `ap_done`.
6. At the same time, calculate the deep-space satellites on the PS with `SatrecArray(deep).sgp4(jd, fr)`.
7. Verify the results against `SatrecArray(all).sgp4()`.

### 6.2 Phase 2: Rust production host (ZCU104 / KV260)

- **Registers:** use `uio_pdrv_genirq` → `/dev/uioN`, with the `memmap2` crate or the `uio` crate (`map_resource(0)`) [R19][R20].
- **DMA buffers:** use `u-dma-buf` (the `ikwzm,u-dma-buf` DT node) [R21].
  - Read the physical address from `/sys/class/u-dma-buf/<name>/phys_addr`.
  - Set `sync-mode` to select the cache behavior.
- **Init:** compile the Vallado `SGP4.cpp` with the `cc` crate. Call `sgp4init` through FFI.
  - Then the init is **bit-identical** to `python-sgp4` and Skyfield.
  - A pure-Rust init (the `sgp4` crate [R4]) is an alternative. But its internal constants are not a public, stable API.
- Cross-compile with the `aarch64-unknown-linux-gnu` target and the `aarch64-linux-gnu-gcc` linker [R22].
- Load the bitstream:
  - On the KV260, use `xmutil unloadapp; xmutil loadapp sgp4` [R23].
  - On the ZCU104, use fpga-manager.

### 6.3 Skyfield integration

- **Minimum change:** add a batch function `propagate_many(sats, t) → (r[S,N,3], v, err)`. It sends the near-earth satellites to the FPGA and the deep-space satellites to `SatrecArray`.
- **Drop-in option:** make a Satrec-compatible `.model` object with `sgp4(jd, fr)` and `sgp4_array(jd, fr)`. Then `EarthSatellite._position_and_velocity_TEME_km` (`sgp4lib.py:169`) works with no change.
- Keep the nutation and the precession on the PS (one time for each time step). For `find_events` work, do TEME→ITRS in the PL (§4.8).

---

## 7. "Super cluster" design (ZCU104 + KV260 + PYNQ-Z2)

```
            ┌──────────── coordinator (PC, Rust/Python) ─────────────┐
            │ fetch TLE/OMM (CelesTrak / Space-Track) → dedupe        │
            │ split catalog by throughput weight → push records + grid │
            └───────┬───────────────────┬────────────────────┬────────┘
                1 GbE              1 GbE                1 GbE
            ┌───────▼──────┐   ┌────────▼───────┐   ┌────────▼───────┐
            │ ZCU104 (≈70%) │   │ KV260 (≈28%)   │   │ PYNQ-Z2 (≈2%)  │
            │ 4 lanes + PS  │   │ 2 lanes + PS   │   │ dev / canary   │
            │ deep-space PS │   │ deep-space PS  │   │ regression     │
            └───────┬───────┘   └────────┬───────┘   └────────┬───────┘
                    └──── events only (conjunction candidates, AOS/LOS) ──► coordinator
```

- The propagation is **fully parallel by satellite**. Divide the catalog by the measured throughput. The weights are ≈ 1.2 : 0.5 : 0.03.
- **Conjunction screening across boards:** each board needs the positions from all other boards. A 1 GbE link cannot carry the raw ephemerides (§4.8). Thus use two passes:
  1. **Coarse pass:** each board sends a voxel occupancy bitmap for each time step. This bitmap is small, and you can compress it.
  2. **Fine pass:** the coordinator sends back the lists of voxels with collisions. Each board sends only the satellites in these voxels.
- Use the PYNQ-Z2 as the **canary node**. Each new bitstream and each new catalog runs first on the Z2 against the golden reference.
- **Example:** the full catalog for 7 days with a 10 s step is 2.1 × 10⁹ points. At the cluster peak of ≈ 1.7 G prop/s, this is **≈ 1.3 s of compute**. The total time depends on the reduction design.

---

## 8. Code explanation (sketches, not compiled)

### 8.1 HLS kernel top: dataflow and interfaces

```cpp
// sgp4_kernel.cpp  (Vitis HLS)
void sgp4_kernel(const Rec* recs, Out* out, int nsat, int nstep, double dt) {
#pragma HLS INTERFACE m_axi port=recs bundle=gmem0 offset=slave max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=out  bundle=gmem1 offset=slave max_write_burst_length=256
#pragma HLS INTERFACE s_axilite port=return          // 0x00 ap_ctrl, args from 0x10
#pragma HLS DATAFLOW
  hls::stream<Rec> rs("rs");  hls::stream<Out> os("os");
  read_recs(recs, rs, nsat);                 // one 272 B record per satellite
  propagate(rs, os, nsat, nstep, dt);        // II=1 over nsat*nstep points
  write_out(os, out, nsat * nstep);          // long bursts
}

static void propagate(hls::stream<Rec>& rs, hls::stream<Out>& os, int nsat, int nstep, double dt) {
  Rec r; int k = 0;
  for (long i = 0; i < (long)nsat * nstep; i++) {
#pragma HLS PIPELINE II=1
    if (k == 0) r = rs.read();               // a wide stream read is still 1 cycle
    Out o; sgp4_point<float>(r, r.v[T0] + k * dt, o);
    os.write(o);
    k = (k == nstep - 1) ? 0 : k + 1;
  }
}
```

### 8.2 Datapath for one point (the reference math, changed for hardware)

```cpp
static inline double wrap2pi(double x) { return x - TWOPI * hls::floor(x * INV2PI); } // no fmod

template <class F> void sgp4_point(const Rec& R, double t, Out& o) {
  const double* p = R.v;  double t2 = t*t, t3 = t2*t, t4 = t3*t;
  // ---- Stage A: secular + drag, float64 (mode A) ---------------------------------
  double xmdf  = p[MO] + p[MDOT]*t;
  double delm  = p[XMCOF] * (cube(1.0 + p[ETA]*(double)hls::cos((F)wrap2pi(xmdf))) - p[DELMO]);
  double dtmp  = p[OMGCOF]*t + delm;                     // zero for isimp==1 (packed as 0)
  double mm    = xmdf + dtmp,  argpm = p[ARGPO] + p[ARGPDOT]*t - dtmp;
  double nodem = p[NODEO] + p[NODEDOT]*t + p[NODECF]*t2;
  double tempa = 1.0 - p[CC1]*t - p[D2]*t2 - p[D3]*t3 - p[D4]*t4;
  double tempe = p[BC4]*t + p[BC5]*((double)hls::sin((F)wrap2pi(mm)) - p[SINMAO]);
  double templ = p[T2COF]*t2 + p[T3COF]*t3 + t4*(p[T4COF] + t*p[T5COF]);
  double am = p[AO]*tempa*tempa,  nm = p[NO]/(tempa*tempa*tempa);   // no pow()
  double em = p[ECCO] - tempe;
  int err = (em >= 1.0 || em < -0.001) ? 1 : (nm <= 0.0) ? 2 : 0;
  em = em < 1e-6 ? 1e-6 : em;
  mm += p[NO]*templ;
  // ---- Stage B: everything below is float32 on angles already in [0, 2π) ---------
  F argp = wrap2pi(argpm), node = wrap2pi(nodem), u0 = wrap2pi(mm + argpm);
  F ep = em, a = am, sa, ca;  hls::sincos(argp, &sa, &ca);
  F axnl = ep*ca, tmp = F(1)/(a*(F(1) - ep*ep));
  F aynl = ep*sa + tmp*F(p[AYCOF]);
  F u = u0 + tmp*F(p[XLCOF])*axnl, eo1 = u, s, c, tem5;
  for (int k = 0; k < KITER; k++) {                       // fully unrolled, no early exit
#pragma HLS UNROLL
    hls::sincos(eo1, &s, &c);
    tem5 = (u - aynl*c + axnl*s - eo1) / (F(1) - c*axnl - s*aynl);
    tem5 = tem5 > F(0.95) ? F(0.95) : tem5 < F(-0.95) ? F(-0.95) : tem5;
    eo1 += tem5;
  }
  bool nconv = hls::fabs(tem5) > F(1e-6);                  // the PS recomputes these points
  // ... short-period terms (3 sqrt, 1 atan2), 3 sincos for su/xnode/xinc,
  //     ux..vz, r = mrt*RE*u, v = (mvt*u + rvdot*v)*VKMS  — the same lines as Vallado §2.2 step 6
  // err |= pl<0 ? 4 : mrt<1 ? 6 : 0;  o.err = err | (nconv << 7);
}
```

Notes on this code:
- `wrap2pi` uses a multiplication and `floor`. It does not use `fmod`.
  - Its sign convention is different from C `fmod`.
  - All later uses of the angle are periodic. Thus r and v stay the same.
- `nm = no/tempa³` replaces `xke/pow(am, 1.5)`. The two formulas are equal by algebra. This change removes one `pow` core.
- The Vallado loop uses `sin` and `cos` from the **start** of the last pass. The unrolled loop does the same. Thus the results stay comparable.

### 8.3 Mode B angle accumulator (uniform grid)

```cpp
ap_uint<64> M_bam = R.mo_bam, dM = R.dmo_bam;   // packed on the PS: round(x / 2π · 2^64)
for (...) {
#pragma HLS PIPELINE II=1
  float mm_f = (float)M_bam * float(2*M_PI / 18446744073709551616.0); // [0, 2π)
  M_bam += dM;                                  // exact mod 2π, 1 cycle, 0 DSP
}
```

### 8.4 PYNQ host (Python prototype)

```python
from pynq import Overlay, allocate
from sgp4.api import Satrec, SatrecArray
import numpy as np

ol  = Overlay("sgp4.bit");  ip = ol.sgp4_kernel_0
sats = [Satrec.twoline2rv(l1, l2) for l1, l2 in tles]
near = [s for s in sats if s.method == 'n']
recs = allocate((len(near), 34), dtype='f8');  recs[:] = pack(near, jd0, fr0)   # §4.2
out  = allocate((len(near) * nstep, 8), dtype='f4')
rm = ip.register_map
rm.recs_1, rm.recs_2 = recs.device_address & 0xffffffff, recs.device_address >> 32
rm.out_1,  rm.out_2  = out.device_address  & 0xffffffff, out.device_address  >> 32
rm.nsat, rm.nstep, rm.dt = len(near), nstep, dt
ip.write(0x00, 1)                                  # ap_start
while not (ip.read(0x00) & 0x2): pass              # ap_done
```

### 8.5 Rust host (production sketch)

```rust
let ctrl = uio::UioDevice::blocking_new(0)?.map_resource(0)?;        // AXI-Lite registers
let recs = UDmaBuf::open("udmabuf0")?;  let out = UDmaBuf::open("udmabuf1")?;
pack_records(&tles, recs.as_mut_slice::<f64>(), jd0, fr0);          // sgp4init through FFI
w64(&ctrl, OFF_RECS, recs.phys()); w64(&ctrl, OFF_OUT, out.phys());  // offsets from x*_hw.h
w32(&ctrl, OFF_NSAT, n); w32(&ctrl, OFF_NSTEP, m); wf64(&ctrl, OFF_DT, dt);
w32(&ctrl, 0x00, 1);  while r32(&ctrl, 0x00) & 0x2 == 0 {}             // or block on the IRQ
```

---

## 9. Performance and efficiency estimates

### 9.1 Formulas

```
peak_props/s  = lanes × f_clk / II
memory_bound  = DDR_write_BW_effective / bytes_per_point
effective     = min(peak, memory_bound, reduction_bound)
efficiency    = effective / board_power  [prop/s/W]
```

### 9.2 Baselines (the ARM CPU numbers are **estimates**. Milestone M0 measures them.)

| Platform | prop/s | Source |
|---|---|---|
| Cortex-A53 × 4 @ 1.2–1.5 GHz (ZCU104/KV260 PS) | ≈ 2–3 M (**estimate**) | Scaled from x86. An in-order core is ≈ 5–8× slower than Zen 4 on this code. |
| Cortex-A9 × 2 @ 650 MHz (Z2 PS), Vallado C++ | ≈ 0.3 M (**estimate**) | Scaled from x86 |
| x86, 1 thread, `python-sgp4` `SatrecArray` | ≈ 3 M | [R3] (self-reported) |
| x86, 16 threads, AVX-512 (astroz, 7840U) | ≈ 303 M | [R3] (self-reported) |
| NVIDIA A100, jaxsgp4 | ≈ 2.5 G | [R2] (calculated: 9,341 × 1,000 / 3.8 ms) |

### 9.3 FPGA estimates

| Board | Peak (compute) | Expected sustained (r-only output) | Power (estimate) | prop/s/W | Speed-up against own ARM | Against 1 x86 thread |
|---|---|---|---|---|---|---|
| ZCU104 | 1.2 G | Memory-bound without on-chip reduction. ≈ 1.2 G with reduction. | ≈ 20–30 W | **≈ 40–60 M** | **≈ 400×** | ≈ 400× |
| KV260 | 500 M | ≈ 300–500 M (≈ 6 GB/s write) | ≈ 10–15 W | **≈ 30–50 M** | **≈ 170–250×** | ≈ 100–170× |
| PYNQ-Z2 | 31 M | ≈ 30 M (DDR3 can do it) | 3–5 W | ≈ 6–10 M | **≈ 100×** | ≈ 10× |
| Reference: A100 | 2.5 G | — | ≈ 400 W (board) | ≈ 6 M | — | — |
| Reference: 7840U, 16 threads | 303 M | — | ≈ 28 W | ≈ 11 M | — | — |

**Conclusion:**
- For raw speed, an A100 is about 2–5× faster than the ZCU104.
- For energy for each propagation, we expect the Zynq boards to be about **5–8× better**.
- Against the ARM CPUs on the same boards, the gain is **two orders of magnitude**. This is the use case for edge nodes, satellites, and SSA nodes that run all the time.
- **Data movement** limits the useful cluster output. The math does not.

### 9.4 Latency

- The estimated pipeline depth is 400–800 cycles.
  - Each sincos and each fdiv adds about 20–30 cycles.
  - The 5 Kepler passes are in series.
- At 250 MHz, the latency is **≈ 2–3 µs** for each point.
- The latency is fixed. This is useful for real-time tracking loops.

### 9.5 Example job: all LEO objects × Brahe stations × 15 days

**Job definition:**
- 29,018 LEO objects (§3.1) × 117 Brahe stations (§3.2) = **3,395,106 (satellite, station) pairs**.
- Time span: 15 days.
- Output: every pass event (rise, culmination, set) for every pair. The rise and set use 0° elevation.
- "Exact" means a time precision of about 1 ms, the same as Skyfield `find_events`.

**Measured rates on this Mac (Apple M4 Max, 1 thread, Skyfield 1.55, sgp4 2.27, 2026-12-05):**

| Test | Measured result |
|---|---|
| (a) `SatrecArray.sgp4`: 2,000 LEO satellites × 8,640 steps | **7.66 M prop/s** |
| (b) Skyfield `find_events`: 30 random pairs, 15 days each | **9.8 ms for each pair**. 19.6 events/pair/day (≈ 6.5 passes/pair/day). |
| (c) Skyfield `sat.at()` → ITRS, then a numpy horizon test for all 117 stations: 10 s grid, 15 days (129,600 steps) | **0.048 s for each satellite** (grid flags only, no event refinement) |

We used a small test script for these measurements, and then deleted it.

**Size of the job:**

| Quantity | Value |
|---|---|
| Grid points with a 10 s step | 29,018 × 129,600 = **3.76 × 10⁹** propagations |
| Horizon tests | 3.76 × 10⁹ × 117 = **4.4 × 10¹¹** |
| Events (rise + culmination + set) | 3,395,106 × 19.6 × 15 ≈ **1.0 × 10⁹** (≈ 3.3 × 10⁸ passes) |
| Output size with 8 B for each event | ≈ **8 GB** (sat 15 bit, station 7 bit, time in 10 ms units 27 bit, type 2 bit) |

**Time to do the job:**

| Method | Calculation | Time |
|---|---|---|
| Skyfield `find_events`, 1 core | 3,395,106 × 9.8 ms | **≈ 9.2 h** (from the measured rate) |
| Skyfield `find_events`, 14 cores (≈ 11 cores of effective speed) | 9.2 h / 11 | ≈ 50 min (**estimate**) |
| Skyfield vectorized (c) + event refinement, 1 core | 29,018 × 0.048 s = 23 min grid. Refinement: 1.0 × 10⁹ events × ≈ 10 SGP4 calls / 7.66 M/s ≈ 22 min. | ≈ 45 min (**estimate**) |
| Skyfield vectorized + refinement, 14 cores | 45 min / 11 | ≈ 4 min (**estimate**) |
| **ZCU104** (2 SGP4 lanes + 234 horizon testers, 300 MHz) | Grid: 3.76 × 10⁹ / 6 × 10⁸ = 6.3 s. Refinement in the PL (mode A, 3 Newton steps): 3 × 10⁹ / 6 × 10⁸ = 5 s. | **≈ 12 s of compute (estimate)** |
| ZCU104, 1 SGP4 lane + 117 horizon testers (fallback) | double the time | ≈ 23 s (**estimate**) |
| ZCU104 output of 8 GB through 1 GbE (≈ 115 MB/s) | 8 GB / 115 MB/s | **≈ 70 s**. Rise and set only (5.3 GB): ≈ 46 s. |

**PL design for this job (ZCU104):**
1. The PS calculates `cos`/`sin` of GMST82 for each grid step one time. The table is 129,600 × 8 B ≈ 1 MB, and it fits in the URAM.
2. Each lane rotates TEME → ITRS with 4 multiplications for each point (z does not change).
3. Each lane feeds 117 fixed-point horizon testers. A tester calculates `(r − G)·u > 0`, where G is the station position and u is the station "up" vector.
   - Positions in 64 m units fit into 18 bits. Thus one tester uses 3 DSP48E2 multiplications.
   - 234 testers × 3 DSP = 702 DSP. 2 SGP4 lanes ≈ 800 DSP. The total is ≈ 1,500 of 1,728 DSP (87 %). **This budget is tight.** M2 must verify it.
4. A change of the flag between two grid points marks an event. The PS sends these events back to the PL for Newton refinement in mode A (arbitrary time). Each Newton step uses r and v.
5. For a minimum elevation above 0°, the refinement step uses the exact elevation formula.

**Results:**
- **Compute speed-up of the ZCU104** (estimate): ≈ 2,800× against `find_events` on 1 core. ≈ 230× against the vectorized code on 1 core. ≈ 20× against the vectorized code on all 14 cores of an M4 Max.
- **The 1 GbE output is the largest part of the total time** (≈ 70 s of ≈ 85 s). To make it faster, keep the events on the board or compress them.
- **Physical accuracy:** the TLE error for LEO is ≈ 38 km after 7 days [R14], and it is larger after 15 days. Starlink satellites also maneuver. Thus a 15-day event time can have an error of seconds to tens of seconds. The "1 ms" precision is only arithmetic precision.
  - **Recommendation:** calculate the job again after each TLE/OMM update (2–3 times each day). The ZCU104 can do this in about 1–2 min, and a CPU needs 4 min to 9 h.
- **Input data:** CelesTrak `active` gives only 15,021 of the 29,018 LEO objects. For all objects, use Space-Track OMM (§3.1).

### 9.6 Grid step of 1 s, and billing by the second

**A billing precision of 1 s does not need a 1 s grid step.**
- The grid step controls only the detection of a pass.
- The refinement step (§9.5, step 4) controls the time precision. With a 10 s grid, the event times are precise to about 1 ms.
- A 10 s grid can miss a pass that is shorter than 10 s. Such a pass only touches the horizon, and it is almost never usable for communication.
- To find these short passes, add a "near miss" test in the PL. The test uses the velocity to find a maximum elevation near the threshold between two grid points. Then the PL refines this candidate. This test is cheap.

**Time for a 1 s grid** (29,018 LEO objects × 117 stations × 15 days):

| Method | 10 s grid | 1 s grid |
|---|---|---|
| Grid points | 3.76 × 10⁹ | **3.76 × 10¹⁰** (10×) |
| Skyfield `find_events`, 14 cores | ≈ 50 min | ≈ 50 min (it does not use a fixed grid, and its precision is already ≈ 1 ms) |
| Skyfield vectorized + refinement, 1 core | ≈ 45 min | ≈ 4.1 h |
| Skyfield vectorized + refinement, 14 cores | ≈ 4 min | **≈ 23 min** |
| **ZCU104 compute** | ≈ 12 s | **≈ 68 s** (grid 63 s + refinement 5 s) |
| ZCU104 compute + 8 GB output through 1 GbE | ≈ 85 s | **≈ 2.3 min** |

All values in this table are estimates, except the 1-core rates that §9.5 measured.

- The output size does not change (≈ 8 GB), because the number of passes does not change.
- With a 1 s grid, the compute time is larger than the transfer time. Thus the FPGA advantage increases: ≈ 20× in compute and ≈ 10× in total time, against 14 M4 Max cores.

**Billing rules:**
1. **A prediction is not a measurement.** After 15 days, the TLE error can be tens of km. Thus a predicted pass time can have an error of seconds to tens of seconds. **Use the contact log of the ground station for billing.** Use the prediction only for scheduling.
2. **"Above the horizon" is not "usable for contact".** An antenna usually needs an elevation of 5–10° or more. Terrain and buildings also block some directions. Use the horizon mask of each station (§9.7).

**Recommendation:** use a 10 s (or 5 s) grid, the refinement step, and the real horizon mask of each station.

### 9.7 More ground stations

The 68 s result in §9.6 is for the **117 Brahe stations only**. It is not for all ground stations on Earth.

| Station set | Stations | ZCU104 compute, 1 s grid (estimate) |
|---|---|---|
| Brahe (§9.5) | 117 | ≈ 68 s |
| Brahe + Starlink gateways | 420 | ≈ 4–5 min |
| All SatNOGS stations | 4,616 | ≈ 40 min without a pre-filter. ≈ 3–5 min with a geographic pre-filter. |

- The DSP budget limits the ZCU104 to about 117–234 parallel horizon testers. For more stations, the PL divides the stations into groups and does one grid pass for each group.
- **Geographic pre-filter:** at one time, a LEO satellite is visible from only about 4 % of the Earth surface (550 km altitude, 0° elevation).
  - The PS puts the stations into a table of latitude/longitude cells.
  - For each point, the PL reads the cell of the sub-satellite point and tests only the stations near that cell.
  - With many stations, this filter is necessary.
- When the number of stations increases, the FPGA advantage against the CPU also increases.

### 9.8 Horizon mask (360° azimuth × minimum elevation)

**Data format:** each station has 360 values, one for each 1° of azimuth. Each value is the minimum usable elevation in that direction.
A satellite is usable when **elevation ≥ mask[azimuth]**.

**PL design: two test stages**

```
SGP4 lane ─► satellite position (ITRS)
     │
     ▼
Stage 1: horizon test (117 testers, all in parallel, design of §9.5)
  "Is the satellite above the horizon plane?"   3 multiplications
  About 95 % of the (point, station) combinations stop here.
     │ about 5 % continue
     ▼
Stage 2: mask test (about 16 shared units)
  1. Rotate (r − G) into the local frame of the station (east, north, up).
  2. Calculate the azimuth with a CORDIC (LUT only, no DSP).
  3. Read mask[azimuth] from BRAM.
  4. Compare: elevation ≥ mask?
     │
     ▼
Output only the changes (enter / leave the usable region)
```

- **Memory:** 117 stations × 360 values × 2 B ≈ **84 KB**. This fits easily into the on-chip BRAM.
- **Why two stages:** the azimuth calculation is expensive. Stage 1 removes about 95 % of the combinations. Thus stage 2 needs only about 16 units, not 117.
- **Refinement:** the mask is a step function of the azimuth. Thus the Newton method does not work well at a step. Use bisection (≈ 15 steps) for these events. Interpolate the mask linearly between the 1° values to make the function smooth.

**Time (ZCU104, 1 s grid, 29,018 LEO objects × 117 stations × 15 days, estimate):**

| | No mask | 360° mask |
|---|---|---|
| Grid scan | ≈ 63 s | ≈ 63 s (stage 2 runs in parallel with stage 1) |
| Event refinement | ≈ 5 s (3 Newton steps) | ≈ 25 s (≈ 15 bisection steps) |
| **Total compute** | **≈ 68 s** | **≈ 90 s** |
| If the DSP budget allows only 1 SGP4 lane | — | ≈ 3 min |

- **The DSP budget is tight.** §9.5 already uses ≈ 87 % of the DSPs. Stage 2 needs about 130 DSPs more for the local-frame rotation. Thus the design can have only 1 SGP4 lane. M2 must verify this.
- **The output decreases.** The mask removes the low-elevation passes. We estimate 20–40 % fewer events. Thus the transfer time also decreases.

**CPU comparison:**
- Skyfield `find_events` accepts only one fixed elevation. It does not accept a 360° mask.
- Thus the CPU must use the vectorized method: calculate the azimuth and the elevation, read the mask, and compare.
- Estimate for 14 M4 Max cores with a 1 s grid: ≈ 23 min increases to **≈ 40–60 min**.
- Thus, with a mask, the FPGA compute is about **30× faster** (estimate).

**Sources of mask data:**
- Ground station operators (KSAT, AWS, and others) usually do not publish masks. Ask the operator for the mask.
- Alternative: calculate the terrain horizon of each station from elevation data, for example SRTM. This gives the terrain blockage. It does not give the blockage from buildings.

---

## 10. GPU alternative

This section answers two questions:
- How do we do the same job on a GPU?
- How does a GPU improve the job?

All GPU times in this section are **estimates**. We did not run GPU code. §10.6 shows the method of the estimate.

### 10.1 Prior GPU work

| Work | Platform | Result | Precision |
|---|---|---|---|
| `jaxsgp4` [R2][R36] | A100 (and T4), JAX `jit` + `vmap` | 9,341 satellites × 1,000 steps in 3.8 ms ≈ **2.5 G prop/s**. ≈ 1592× against serial C++ on one Xeon core. T4: ≈ 250× for batches above ≈ 100,000. | **FP32.** Median error < 1 km after 2 weeks. The p95 error increases by ≈ 2 km/week, because the secular terms are in FP32. |
| dSGP4 [R5][R37] | PyTorch, CPU/GPU | Differentiable, batched. GPU throughput figures not verified. | FP64 by default. The accuracy decreases in FP32. |
| keplemon CUDA [R38] | Rust + `cudarc` | One thread for each (satellite, time). Self-reported: up to 41× for large constellations. The GPU is slower below ≈ 1,000 propagations. | FP64 (probably) |
| Kayhan `sgp4.gl` [R39] | WebGPU / WebGL in a browser | Visualization of many tracks. No benchmark. | Not stated |

- **We found no published GPU code that does SGP4 and ground-station visibility in one fused kernel.** One 2026 workshop paper mentions GPU pass prediction. We could not read its numbers [R40].
- The existing GPU propagators write r and v to memory for each point. For our job, that output would be 3.76 × 10¹⁰ × 24 B ≈ **900 GB**. Thus a fused kernel is necessary (§10.3).

### 10.2 GPU hardware facts

| GPU | FP32 TFLOPS | FP64 : FP32 | Memory | Power | Price (approximate) |
|---|---|---|---|---|---|
| RTX 4090 | 82.6 | 1 : 64 | 24 GB | 450 W | $1,599 (launch) **(verify)** |
| RTX 5090 | ≈ 104.8 | not found | 32 GB, 1,792 GB/s | 575 W | $1,999 (MSRP) |
| A100 (PCIe / SXM) | 19.5 | 1 : 2 | 80 GB, ≈ 2 TB/s | 300 / 400 W | not found |
| H100 (PCIe / SXM) | 67 (SXM) | 1 : 2 | 80 GB, 2.0–3.35 TB/s | 350 / 700 W | ≈ $25–40k (estimate) |
| L4 | 30.3 | ≈ 1 : 64 | 24 GB, 300 GB/s | 72 W | rental ≈ $0.2–0.9/h |
| Jetson AGX Orin 64GB | ≈ 5.3 | — | 64 GB LPDDR5 (shared) | 15–60 W | $1,999 |
| **Apple M4 Max, 40-core GPU (your Mac)** | ≈ 16–18 **(unverified)** | **no FP64** | 546 GB/s, unified | ≈ 45–50 W (GPU) | — |

Sources: [R41]. The consumer FP64 ratios come from third-party sites.

**Important facts for SGP4:**
- **Consumer NVIDIA GPUs run FP64 at 1/64 of the FP32 rate.** Thus an FP64 SGP4 kernel on an RTX card is slow. The A100 and the H100 run FP64 at 1/2 of the FP32 rate.
- **Apple GPUs have no FP64.** Metal does not support `double`. MLX and PyTorch MPS also do not support float64 on the GPU [R42]. Metal supports 64-bit integers, but the speed is not known [R42].
- **Thus the mixed-precision design of §4.3 is necessary on consumer GPUs and on Apple GPUs.** The 64-bit integer angle accumulator (mode B) works on both.

### 10.3 GPU design for the job of §9.5 (fused kernel)

**Principle:** do not write positions to memory. Each thread propagates, tests the visibility, and writes only the events. This is the same principle as the FPGA design.

```
Kernel 1 (grid scan, fused):
  thread = 1 satellite × 1 chunk of K time steps (for example K = 256)
  warp   = 32 satellites at the same time step
  ┌───────────────────────────────────────────────────────────────┐
  │ load the packed record (34 values) into registers, one time    │
  │ for k in chunk:                                                │
  │   angles += rates           (64-bit integer, mode B, exact)    │
  │   SGP4 in FP32              (Kepler with __sincosf)            │
  │   TEME → ITRS               (GMST[k] from constant memory,     │
  │                              same address for the whole warp)  │
  │   for s in 117 stations:    (station table in constant memory) │
  │       bit[s] = u_s·r − c_s > 0      (3 FMA)                    │
  │   changed = bits XOR old_bits                                  │
  │   if changed: append events (warp-aggregated atomic)           │
  └───────────────────────────────────────────────────────────────┘
Kernel 2 (refinement):
  thread = 1 event
  Newton (no mask, 3 steps) or bisection (mask, ≈ 15 steps), FP32 + integer angles
  mask table (84 KB) in shared memory or read-only cache
Host:
  pinned buffers, 2 streams, copy the events of chunk n while chunk n+1 runs
```

**Design rules:**
1. **Warp layout.** All 32 threads of a warp use the same time step. Thus the GMST value and each station value are the same for the whole warp. Constant memory then broadcasts each value in one access [R43].
2. **Precision.**
   - On RTX and Apple GPUs, use FP32 + 64-bit integer angles (mode B).
   - For the drag term `templ`, use float-float arithmetic (≈ 46 bits, ≈ 10–20 FP32 operations for each operation) [R44].
   - On A100/H100, you can use FP64 directly for stage A (mode A).
3. **Trigonometry.**
   - `__sincosf` is fast, and its absolute error is 2⁻²¹·⁴ ≈ 3.6 × 10⁻⁷ for inputs in [−π, π] [R45]. That is ≈ 2.5 m at 7,000 km.
   - Use `__sincosf` in the Kepler passes. The Newton steps correct the error.
   - Use the accurate `sincosf` (2 ULP) for the 3 final orientation angles.
   - **Do not use `--use_fast_math` for the whole file.** It changes all functions, and it removes the denormal numbers [R46].
4. **Event output.** Most steps have no event. A warp-aggregated atomic adds the events of a warp to the global buffer with one atomic operation [R47].
5. **Overlap.** Divide the 15 days into time chunks. Copy the events of one chunk to the host while the GPU calculates the next chunk. Use pinned memory and 2 streams [R48].
6. **Multiple GPUs.** Divide the satellites between the GPUs. The satellites are independent.

### 10.4 How the GPU improves the job

| Improvement | Effect |
|---|---|
| **Fused kernel** (no position output) | Removes ≈ 900 GB of memory traffic for a 1 s grid. This is the most important improvement. |
| Mixed precision + 64-bit integer angles | Uses the FP32 units. Does not use the slow FP64 units (1/64 on RTX, none on Apple). |
| Warp-uniform time step | GMST and station data come from constant memory with no conflicts. |
| Event compaction | Writes ≈ 8 GB of events, not 4.4 × 10¹¹ visibility flags. |
| **Two-level grid** (also for the FPGA and the CPU) | A coarse step (for example 60 s) with a cone test that is wider by the maximum motion in one step. Then a 1 s step only in the candidate windows. Each satellite is visible from a station only a few percent of the time. Thus this cuts the fine work by ≈ 10–20× (estimate). |
| Geographic pre-filter (§9.7) | Necessary for thousands of stations. Same method as on the FPGA. |

### 10.5 Software stack

| Platform | Kernel language | Host |
|---|---|---|
| NVIDIA (RTX, A100, H100, L4, Jetson) | CUDA C++ | Python: CuPy `RawKernel` or pybind11. Rust: `cudarc`. |
| **Apple M4 Max (your Mac)** | Metal Shading Language | Python: MLX `mx.fast.metal_kernel` [R49]. Or Swift / `metal-cpp`. |
| Any | — | `python-sgp4` `Satrec` for the init. Pack the same 34-value record as the FPGA (§4.2). |

- **Do not use JAX on Metal.** The `jax-metal` plugin is not maintained, and it fails with JAX 0.5.1 and later (forum report, unverified) [R42].
- The verification plan (§11) is the same for the GPU. Use the same golden data and the same acceptance criteria.

### 10.6 Estimate for the job (29,018 LEO × 117 stations × 15 days, 1 s grid)

**Method of the estimate:**
- Work for each point: SGP4 ≈ 1,500–4,000 FP32 instruction slots, and 117 station tests ≈ 600 slots.
  - The upper SGP4 value comes from the `jaxsgp4` result: 2.5 G prop/s on an A100 with 9.75 × 10¹² FMA/s.
  - The lower value is a hand-tuned CUDA kernel.
- Efficiency: 50 % of the peak FP32 rate.
- Result: RTX 4090 ≈ **6 × 10⁹ points/s** for the fused kernel. We scale the other GPUs by their FP32 TFLOPS.

| Platform | Points/s (fused, estimate) | Grid scan, 1 s grid | Refinement | **Total, 1 s grid** | **Total, 10 s grid** | Power | Energy for the 1 s job |
|---|---|---|---|---|---|---|---|
| RTX 5090 | ≈ 7.6 G | ≈ 5 s | < 1 s | **≈ 6 s** | ≈ 1 s | 575 W | ≈ 3.5 kJ |
| RTX 4090 | ≈ 6 G | ≈ 6.3 s | < 1 s | **≈ 7–8 s** | ≈ 1.2 s | 450 W | ≈ 3.4 kJ |
| H100 SXM | ≈ 4.9 G | ≈ 7.7 s | < 1 s | ≈ 9 s | ≈ 1.5 s | 700 W | ≈ 6 kJ |
| L4 | ≈ 2.2 G | ≈ 17 s | ≈ 1 s | ≈ 18 s | ≈ 3 s | 72 W | ≈ 1.3 kJ |
| A100 | ≈ 1.4 G | ≈ 27 s | ≈ 2 s | ≈ 29 s | ≈ 5 s | 400 W | ≈ 12 kJ |
| **Apple M4 Max GPU** | ≈ 1.2 G **(large uncertainty)** | ≈ 31 s | ≈ 2 s | **≈ 33 s** | ≈ 5 s | ≈ 50 W | ≈ 1.7 kJ |
| **ZCU104 (FPGA, §9.6)** | 0.6 G | 63 s | 5 s | **≈ 68 s** | ≈ 12 s | ≈ 25 W | ≈ 1.7 kJ |
| Jetson AGX Orin 64GB | ≈ 0.39 G | ≈ 96 s | ≈ 5 s | ≈ 100 s | ≈ 15 s | 15–60 W | ≈ 4 kJ |
| CPU, M4 Max 14 cores (§9.6) | — | — | — | ≈ 23 min | ≈ 4 min | ≈ 60–90 W | ≈ 100 kJ |

- With a 360° mask (§9.8), add ≈ 1–3 s on the large GPUs for the bisection. The GPU has no DSP limit like the FPGA. Thus the mask stage does not decrease the GPU speed much.
- The output to the host is ≈ 8 GB of events. PCIe 4.0 x16 moves it in < 1 s. The Apple unified memory needs no copy.
- The energy values include only the GPU or the board. They do not include the host PC.

### 10.7 Conclusion: GPU against FPGA

1. **For raw speed, a desktop GPU wins.** An RTX 4090 is about **10× faster** than the ZCU104 for this job (estimate). It is also easier to program, and it has no DSP limit.
2. **For energy, the FPGA and the efficient GPUs are similar.** The ZCU104, the M4 Max GPU, and the L4 all need ≈ 1.3–1.7 kJ for the 1 s job. An RTX 4090 needs ≈ 3.4 kJ.
   - This corrects the §9.3 statement that the FPGA is 5–8× more efficient. That statement compared the FPGA with an A100 running JAX. Against a hand-tuned fused CUDA kernel, the FPGA advantage in energy is only ≈ 1–2×.
3. **The FPGA is still the correct choice for these cases:**
   - Edge or onboard systems with a power limit of 10–25 W
   - Fixed latency in real-time tracking loops
   - A system that must run all the time, with no PC
4. **The CPU is the slowest choice.** A fused GPU kernel is ≈ 40–200× faster than 14 M4 Max cores (estimate).
5. **Recommendation:**
   1. First, build the fused kernel on the GPU that you already have: the **M4 Max GPU** with Metal or MLX. This needs no new hardware. It also gives a measured number in place of the estimate.
   2. If you need more speed, use an RTX 4090/5090 with CUDA.
   3. Continue with the FPGA plan for edge use and for low power.
   4. The **two-level grid** (§10.4) helps all platforms. Implement it first.

---

## 11. Verification plan

1. **Golden data:** run `python-sgp4` `SatrecArray` on these inputs, with a 1 min step over ±7 days:
   - The Vallado `SGP4-VER.TLE` (in `/Volumes/MAC_STUDIO_EXTERNAL/Github/sgp4`).
   - The full CelesTrak catalog.
2. **C simulation** (g++ or `vitis_hls csim`):
   - Report the p50/p99/maximum position error (m) and velocity error (mm/s).
   - Report the error-code match rate.
   - Do a KITER sweep. Compare mode A and mode B.
3. **Acceptance criteria:**
   - Float mode: p99 ≤ 1 m and maximum ≤ 2 m.
   - All error codes must agree.
   - The float64 verification bitstream must pass Skyfield `test_appendix_c_satellite` (1e-8 km).
4. **C/RTL co-simulation:** run a few hundred points for each board part.
5. **On the hardware:** for each build, verify random catalog subsets against the PS golden data. The Z2 canary runs this test each day.

---

## 12. Risks and mitigations

| Risk | Effect | Mitigation |
|---|---|---|
| The cost of `hls_math` sincos/atan2 is larger than the estimate | Fewer lanes | Use CORDIC, or a table + polynomial sincos for inputs already in [0, 2π). Use one sincos for each sin/cos pair. |
| Timing closure at 250–300 MHz with float cores | Lower clock | Add latency to each core (`BIND_OP ... latency`). Add pipeline registers. Use 200 MHz as a fallback (−20 % to −33 %). |
| Output bandwidth | Compute lanes stop and wait | r-only output, on-chip reduction (§4.8), HP0–3 in parallel |
| The Kepler solver does not converge at a higher eccentricity | Incorrect points | The nconv flag → the PS calculates the point again in float64 (§4.4) |
| The deep-space share is large in some studies | The PS becomes the bottleneck | Option D2 (resonance table + PL kernel) |
| The Z2 has too few resources | No lane with II = 1 | Share operators with II = 4. Use CORDIC trig on LUTs with no DSP. |
| Visibility testers and the mask stage use too many DSPs (§9.5, §9.8) | Only 1 SGP4 lane, 2× time | Use fixed-point testers on LUTs. Use the geographic pre-filter (§9.7). Share the stage 2 units. |
| GPU: the FP32 secular terms cause km errors (as in `jaxsgp4`) | Incorrect pass times after some days | Use 64-bit integer angles and float-float for `templ` (§10.3). Verify against `python-sgp4` (§11). |
| GPU: the speed of 64-bit integers on Apple GPUs is not known | The M4 Max estimate is wrong | Measure it first (milestone G1). Fallback: float-float angles. |
| Different TLE epoch and time conventions | ≈ 0.3 m errors | Always use the two-part JD. Calculate T0 in float64 on the PS (§2.3). |
| Vitis versions: the Unified IDE replaces `open_project` with `open_component` | Scripts stop working | Use one fixed Vitis version for each board. Keep the Tcl scripts in the repo [R24]. |

---

## 13. Roadmap

| # | Milestone | Output | Board |
|---|---|---|---|
| M0 | Baseline: measure `python-sgp4` and Vallado C++ prop/s on the Mac, the A53, and the A9. Count the deep-space share of the catalog. | Baseline table (replaces the §9.2 estimates) | All PS |
| M1 | Golden model in C++: no branches, packed record, wrap2pi, fixed KITER, mode A/B, template type F | Error report against `python-sgp4` | PC |
| M2 | Vitis HLS csim + csynth for the 3 parts | Real DSP/LUT/II/latency numbers → lane count | PC (Linux + Vitis) |
| M3 | Bring-up on the **ZCU104**: 1 lane, 300 MHz, official PYNQ image, Python host | First hardware results | ZCU104 |
| M4 | **ZCU104** scale-up: 4 lanes, HP0–3, on-chip voxel / visibility reduction | Target ≈ 1 G/s | ZCU104 |
| M5 | Port to the **KV260**: 2 lanes, 250 MHz, Kria-PYNQ host, r-only output | Target ≈ 300–500 M/s | KV260 |
| M6 | Rust host (UIO + u-dma-buf + FFI `sgp4init`), float64 verification bitstream | Production node software | ZCU104, KV260 |
| M7 | **PYNQ-Z2** folded design (1 lane, II = 4, 125 MHz). Canary role. Deep-space path (D1, then D2 if necessary) | Full-catalog coverage and a regression node | All |
| M8 | Cluster coordinator, two-pass conjunction screening, Skyfield batch API | System from end to end | Cluster |

**GPU path (§10). This path can run in parallel with M1–M8.** It uses the same packed record and the same golden data.

| # | Milestone | Output | Hardware |
|---|---|---|---|
| G1 | Fused kernel in Metal (MLX `metal_kernel`): FP32 + 64-bit integer angles, 117 stations, event output | Measured points/s and error report | M4 Max GPU |
| G2 | Two-level grid + refinement kernel + 360° mask | Complete 15-day job, measured time | M4 Max GPU |
| G3 | CUDA port (CuPy or `cudarc`), pinned buffers, 2 streams | Measured time on NVIDIA | RTX 4090/5090 or a cloud L4 |

---

## 14. References

- [R1] Giacomini, *FPGA-based orbit propagation* (Politecnico di Milano thesis) — https://www.politesi.polimi.it/bitstream/10589/210868/3/Thesis.pdf (not accessible, unverified)
- [R2] Priestley & Handley, *jaxsgp4*, arXiv:2603.27830 (2026) — https://arxiv.org/abs/2603.27830
- [R3] astroz Python bindings README (self-reported benchmarks) — https://raw.githubusercontent.com/ATTron/astroz/main/bindings/python/README.md
- [R4] Rust `sgp4` crate (neuromorphicsystems) — https://github.com/neuromorphicsystems/sgp4 · https://docs.rs/sgp4
- [R5] Acciarini, Baydin, Izzo, *Closing the Gap Between SGP4 and High-Precision Propagation via Differentiable Programming*, arXiv:2402.04830 — https://arxiv.org/abs/2402.04830
- [R6] Satellite counts (secondary) — https://aerocorner.com/blog/how-many-satellites-are-in-space/
- [R7] Starlink counts (secondary) — https://aerocorner.com/blog/how-many-starlink-satellites-are-there/
- [R8] ESA SDC9 conjunction screening benchmark — https://conference.sdo.esoc.esa.int/proceedings/sdc9/paper/167/SDC9-paper167.pdf · filtering: https://arxiv.org/pdf/2309.02379
- [R9] CelesTrak GP data formats / OMM / Alpha-5 — https://celestrak.org/NORAD/documentation/gp-data-formats.php
- [R10] `python-sgp4` (Rhodes. Vallado C++), error codes and `SatrecArray` — https://pypi.org/project/sgp4/ · https://github.com/brandon-rhodes/python-sgp4
- [R11] Vitis HLS S_AXILITE control register map (UG1399) — https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/S_AXILITE-Control-Register-Map
- [R12] Floating-Point Operator IP (PG060) resource data — https://download.amd.com/docnav/documents/ip_attachments/floating-point.html
- [R13] ZCU104 board user guide (UG1267) — https://docs.amd.com/v/u/en-US/ug1267-zcu104-eval-bd
- [R14] SGP4 error increase on Starlink, arXiv:2605.19850 — https://arxiv.org/abs/2605.19850
- [R15] K26 SOM product page / DS891 — https://www.amd.com/en/products/system-on-modules/kria/k26.html · https://www.amd.com/content/dam/xilinx/support/documents/data_sheets/ds891-zynq-ultrascale-plus-overview.pdf
- [R16] Kria-PYNQ — https://github.com/Xilinx/Kria-PYNQ · PYNQ allocate: https://pynq.readthedocs.io/en/latest/pynq_libraries/allocate.html
- [R17] KV260 thermal (DS986) — https://docs.amd.com/r/en-US/ds986-kv260-starter-kit/Thermal · review power: https://hothardware.com/reviews/xilinx-kria-kv260-vision-ai-starter-kit-review?page=2
- [R18] Zynq US+ PS CCI / HPC coherency (PG201) — https://docs.amd.com/r/en-US/pg201-zynq-ultrascale-plus-processing-system/CCI-Enablement
- [R19] Linux UIO HOWTO — https://docs.kernel.org/driver-api/uio-howto.html
- [R20] Rust `uio` crate — https://docs.rs/crate/uio/0.6.0/source/README.md · `memmap2` — https://docs.rs/memmap2
- [R21] u-dma-buf — https://github.com/ikwzm/udmabuf
- [R22] Rust aarch64 target — https://doc.rust-lang.org/rustc/platform-support/aarch64-unknown-linux-gnu.html
- [R23] Kria `xmutil` app loading — https://xilinx.github.io/kria-apps-docs/dfx/build/html/docs/dfx_ml_inference.html
- [R24] Vitis HLS pragmas and Tcl (UG1399): pipeline https://docs.amd.com/r/2023.2-English/ug1399-vitis-hls/pragma-HLS-pipeline · dataflow https://docs.amd.com/r/2023.2-English/ug1399-vitis-hls/pragma-HLS-dataflow · export_design https://docs.amd.com/r/2023.2-English/ug1399-vitis-hls/export_design · Unified IDE migration https://docs.amd.com/r/en-US/ug1399-vitis-hls/Migrating-from-Vitis-HLS-to-the-Vitis-Unified-IDE
- [R25] Vallado, Crawford, Hujsak, Kelso, *Revisiting Spacetrack Report #3*, AIAA 2006-6753 — https://celestrak.org/publications/AIAA/2006-6753/
- [R26] Xilinx HLS arbitrary precision types (g++ C simulation) — https://github.com/Xilinx/HLS_arbitrary_Precision_Types
- [R27] CelesTrak GP data formats and usage rules — https://celestrak.org/NORAD/documentation/gp-data-formats.php · groups: https://celestrak.org/NORAD/elements/ · SATCAT format: https://celestrak.org/satcat/satcat-format.php
- [R28] Space-Track API documentation (rate limits, `gp` class, formats) — https://www.space-track.org/documentation
- [R29] Novaspace ground segment market — https://nova.space/hub/product/ground-segment-market-prospects
- [R30] AWS Ground Station antenna locations — https://docs.aws.amazon.com/ground-station/latest/ug/aws-ground-station-antenna-locations.html
- [R31] Brahe ground station datasets — https://duncaneddy.github.io/brahe/latest/learn/datasets/groundstations.html · files: https://github.com/duncaneddy/brahe/tree/main/data/groundstations
- [R32] Starlink ground stations dataset — https://huggingface.co/datasets/28hery/starlink-ground-stations
- [R33] SatNOGS Network API — https://network.satnogs.org/api/stations/ · https://docs.satnogs.org/projects/satnogs-network/en/latest/api.html
- [R34] FCC International Communications Filing System (ICFS) — https://www.fcc.gov/general/international-bureau-filing-system
- [R35] ITU Space Explorer / SNS — https://www.itu.int/hub/es/publication/r-soft-sns-2025/
- [R36] `jaxsgp4` full text (GPUs, FP32, error analysis) — https://arxiv.org/html/2603.27830
- [R37] dSGP4 repository — https://github.com/esa/dSGP4
- [R38] keplemon CUDA README — https://docs.rs/crate/keplemon/3.6.4/source/CUDA_README.md
- [R39] Kayhan `sgp4.gl` — https://militaryaerospace.com/home/news/55320194/kayhan-space-unveils-gpu-accelerated-satellite-propagator-sgp4gl
- [R40] "Track Me Not" (GPU pass prediction, not read) — https://sachinsshetty.github.io/onwards/papers/smops/2026/track-me-not
- [R41] GPU specifications — RTX 4090: https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090.html · RTX 5090: https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090.html · A100: https://images.nvidia.com/data-center/a100/a100-datasheet.pdf · L4: https://www.nvidia.com/en-zz/data-center/l4/ · Jetson AGX Orin: https://nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf · M4 Max GPU: https://www.notebookcheck.net/Apple-M4-40-core-GPU-Benchmarks-and-Specs.920457.0.html · M4 GPU power: https://eclecticlight.co/2025/01/06/power-modes-and-apple-silicon-gpus/
- [R42] Apple GPU float64 limits — Metal forum: https://developer.apple.com/forums/thread/709663 · Metal capabilities: https://developer.apple.com/metal/capabilities/ · PyTorch MPS: https://docs.pytorch.org/docs/2.15/notes/mps.html · MLX FP64 issue: https://github.com/ml-explore/mlx/issues/1905 · jax-metal: https://developer.apple.com/forums/thread/811608
- [R43] Constant memory broadcast behavior (microbenchmark) — https://arxiv.org/pdf/1804.06826
- [R44] Float-float arithmetic — NVIDIA libcu++ fpmp: https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/fp/fpmp.html · double-single on CUDA: https://arxiv.org/pdf/0912.3824
- [R45] CUDA math function accuracy — https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html
- [R46] CUDA C++ Best Practices Guide (fast math, instruction throughput) — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
- [R47] Warp-aggregated atomics — https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/
- [R48] Overlap of transfers and compute — https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/ · https://nvidia.github.io/cuda-rust/async-programming/overlapping-transfers-and-compute.html
- [R49] MLX custom Metal kernels — https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html
- Local code: `/Volumes/MAC_STUDIO_EXTERNAL/Github/sgp4/libsgp4/SGP4.cpp`, `/Volumes/MAC_STUDIO_EXTERNAL/Github/python-skyfield/skyfield/sgp4lib.py`, `skyfield/tests/test_earth_satellites.py`
