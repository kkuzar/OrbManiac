# OrbManiac
OrbManiac: GPU/FPGA-accelerated SGP4 for ground station pass prediction.

Finds all passes of X LEO satellites over Y ground stations during Z days at a fixed time step.
One math source (`core/sgp4vis.h`) runs on 5 backends with one binary contract.
Plan and rules: [`docs/impl/IMPLEMENTATION_PLAN.md`](docs/impl/IMPLEMENTATION_PLAN.md), [`AGENTS.md`](AGENTS.md).

## Run (Mac, in `py/`)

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

## Measured (Apple M4 Max, 14 CPU cores, 32-core GPU)

Catalog: CelesTrak `active` OMM, 2026-12-06T19:19Z, 16,930 records. Job start 2026-12-07T00:00Z, 1 s step, 117 stations, 5° masks.

| Job | Platform | Time (`real`, runs 2 and 3) | Passes | Agreement |
|---|---|---|---|---|
| 1-day: 16,135 LEO, 57 bands, `tail` 2,612 | P2 Rust CPU | 14.9 s, 14.8 s | 9,122,351 (73.0 MB) | reference |
| 1-day | P3 Metal (MLX 0.32.5) | 0.74 s, 0.74 s (with Python start) | 9,122,352 | vs P2: → 99.99998 %, ← 99.99999 % |
| small: 331 sats, 2 test masks | P2 Rust CPU | — | 189,109 | vs golden (189,108): → 99.9995 %, ← 100 % |
| small | P3 Metal | — | 189,109 | vs golden: → 99.9995 %, ← 100 % |
| small | P5 HLS C simulation (2 builds, same bytes) | 6.3 s | 189,109 | vs golden: → 99.9995 %, ← 100 %. vs P2: 100 % |
| small | P4 `svcuda.cu` on the CPU (`cuda/mock`) | 4.1 s (serial) | 189,109 | vs golden: ok. vs P2: 100 % |
| small | P5 `svfpga.py`, 2 mock lanes (`fpga/pynq/mock`) | 6.0 s | 189,109 | vs golden: ok. vs P2: 100 % |
| cosim: 34 sats, 346 steps, 1 band (for M7) | P5 HLS C simulation, 200-step blocks | — | 177 | vs P2: 100 % |
| full: 16,135 LEO × 15 days, 71 bands | P2 Rust CPU | 227.1 s, 228.9 s | 135,485,995 (1.08 GB) | reference |
| full | P3 Metal | 9.8 s, 10.0 s | 135,486,002 | vs P2: → 99.99997 %, ← 99.99998 % |
| full100: 1 % sample (170 sats) × 15 days | P1 golden (1 process) | 583 s | 1,455,591 | — |
| full100 | P2 and P3 | — | 1,455,591 | vs golden: → 99.99993 %, ← 99.99993 % (each) |

pytest: `14 passed` (50 s). `test_cuda_emu` and `test_fpga_host` run the Win10 and ZCU104 code on the Mac CPU (logic only).

P4 on the RTX 3080 Ti, and P5 synthesis, bitstream, and board runs, need the Win10 PC and the ZCU104 (milestones M5, M7, M8, M9). They are not run yet. Steps: [`docs/TUTORIAL_WIN10_ZCU104.md`](docs/TUTORIAL_WIN10_ZCU104.md) (中文: [`docs/TUTORIAL_WIN10_ZCU104_zh.md`](docs/TUTORIAL_WIN10_ZCU104_zh.md)).
