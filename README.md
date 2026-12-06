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

pytest: `10 passed` (39.9 s).

P4 (CUDA), and P5 (FPGA) synthesis and board runs, need the Win10 PC and the ZCU104 (plan milestones M5, M7, M8). They are not run yet.
