# Reproduce all tests by hand

This file tells you how to run every test of this project on your own machines. Use the `Makefile` in the repository root. A person or an LLM agent can follow this file.
Related files: [`Makefile`](../Makefile), [`local.mk.example`](../local.mk.example), [`TUTORIAL_WIN10_ZCU104.md`](TUTORIAL_WIN10_ZCU104.md) (one-time machine setup), [`impl/IMPLEMENTATION_PLAN.md`](impl/IMPLEMENTATION_PLAN.md).
Chinese version: [`REPRODUCE_TESTS_zh.md`](REPRODUCE_TESTS_zh.md). The code blocks are the same. Writing standard: ASD-STE100 structure rules (unofficial).

Rules for all steps:

1. Run every `make` command in the repository root on the Mac. Do not use `make -j`.
2. Put machine values (host names, folders) only in `local.mk`. Git does not track this file.
3. Do not ask for, print, or store a password. The person types it.
4. Do not publish `data/` and `runs/` (section 5).

## 1. What the tests are

### 1.1 Platforms

| ID | Backend | Machine | Program |
|---|---|---|---|
| P1 | Python golden: `sgp4` in float64, one process | Mac CPU, PC CPU, and board CPU (4 x Cortex-A53) | `python -m sv ref` |
| P2 | `svcpu`: Rust driver and C++ core `core/cpu.cpp`, which includes `core/sgp4vis.h`. It uses all cores (rayon). | Mac (ARM64), PC (AMD64, MSVC), and board CPU (ARM64, gcc) | `rust/target/release/svcpu` |
| P3 | Metal, with MLX | Mac GPU | `python -m sv metal` |
| P4 | CUDA | PC GPU (NVIDIA RTX 30-series, `sm_86`) | `cuda/svcuda.exe` (vanilla) and `cuda/svcuda_sync.exe` (`__syncwarp()` after each step) |
| P5 | FPGA: Vitis HLS kernel with N lanes, and a PYNQ host program | ZCU104 | `fpga/pynq/svfpga.py` |

### 1.2 Jobs

| Job | Content (counts are for the catalog in `README.md`) | `prep` options | Reference |
|---|---|---|---|
| small | 331 satellites, 1 day, 2 test masks (`runs/masks_test.json`) | `--days 1 --every 50` | Golden `ref.npy` (P1) |
| d1 | All LEO satellites, 1 day | `--days 1` | P2 `pass.bin` |
| cosim | 34 satellites, 346 steps. It is the input of the HLS co-simulation. | `--days 0.004 --every 500` | P2 `pass.bin` |
| full | All LEO satellites, 15 days | `--days 15` | P2 `pass.bin` |
| full100 | 1 % sample of the satellites, 15 days | `--days 15 --every 100` | Golden `ref.npy` (P1) |

### 1.3 Acceptance

A backend is correct only if `python -m sv cmp OUTPUT REFERENCE` prints `'ok': True`. Do not change the test limits. The agreement is about 99.9999 %.

| Job | Compare | Pass when |
|---|---|---|
| small, full100 | Each `pass*.bin` (P2 `pass.bin` too) with `ref.npy` | `'ok': True` |
| d1, full | Each `pass_*.bin` with `pass.bin` | `'ok': True` |
| cosim | `pass_csim.bin` with `pass.bin`. Then `pass_cosim.bin` with `pass_csim.bin`. | `'ok': True` |
| full100 | P1 on the PC (`ref_win.npy`) and on the board (`ref_zcu.npy`) with P1 on the Mac (`ref.npy`) | `identical to the Mac P1: True` |
| pytest | `make test` | All tests pass |

`make cmp` runs all the comparisons for the files that exist.

## 2. Machines and one-time setup

### 2.1 What to install

| Machine | Install | Details |
|---|---|---|
| Mac | macOS on Apple Silicon. Xcode Command Line Tools (`xcode-select --install`). `uv`. Rust stable (rustup). | `make setup` installs `uv` and Rust if they are missing. Rust goes to `.cache/` in the repository. |
| PC | Windows 10 22H2. NVIDIA RTX 30-series GPU and driver. Visual Studio 2017 Build Tools (MSVC 14.16), workload "Desktop development with C++". CUDA Toolkit 12.5. AMD Vivado and Vitis HLS 2023.2. ZCU104 board files `xilinx.com:zcu104:part0:1.1`. OpenSSH server, default shell `cmd.exe`. Region format of the SSH user: English (United States), decimal sign `.`. | [Tutorial](TUTORIAL_WIN10_ZCU104.md) sections 1.1 to 1.3 |
| Board | ZCU104 with the PYNQ 4.0.0 image on an SD card. A USB 3 SSD, formatted ext4. | [Tutorial](TUTORIAL_WIN10_ZCU104.md) section 4.3 |

- Visual Studio 2017: the path of `vcvars64.bat` is in `cuda/build.bat` and in the variable `VCVARS` of the `Makefile`. If your folder is different, change both. `cuda/build.bat` uses `%CUDA_PATH_V12_5%` (CUDA 12.5). Do not use other CUDA versions.
- Vivado and Vitis HLS: use 2023.2. The free Standard license covers the XCZU7EV. Version 2023.2 has no `vitis-run`. The `Makefile` uses `vitis_hls -f`.
- Region format: with a comma as the decimal sign, Vivado 2023.2 does not run the IP scripts of the block design. Log in as the SSH user and run `powershell -Command "Set-Culture en-US"`. The setting is for each user.
- The PC needs no Git. Windows 10 has `tar`, `curl`, and PowerShell. `make win-setup` installs Rust and `uv` in `WIN_DIR/.cache`. It does not change `PATH`.
- Board: set switch SW6 to DIP 1 = ON and DIP 2, 3, 4 = OFF (SD boot). The kernel has no exFAT and no FUSE, so format the SSD to ext4. Mount it at `ZCU_OUT` with `nofail` in `/etc/fstab`. The user `xilinx` (default PYNQ user name) needs `sudo` with no password.
- PYNQ 4.0.0 is built with Vivado 2025.2. It loads the bitstream of Vivado 2023.2. The register check of `zcu-run` tests this.

### 2.2 SSH

1. Make one alias for the PC and one for the board in `~/.ssh/config` on the Mac:

   ```text
   Host win
     HostName <PC address>
     User <Windows user>
     IdentityFile ~/.ssh/id_ed25519

   Host zcu
     HostName <board address>
     User xilinx
     IdentityFile ~/.ssh/id_ed25519
   ```

2. Copy the public key of the Mac to the PC and to the board (tutorial sections 1.3 and 4.3). The person types the password. Do not put a password in a command, a file, or a log. If a machine gets a new address, change its `HostName`.
3. Check the connections. Each command must run with no password prompt:

   ```sh
   ssh win "echo ok"
   ssh win "nvidia-smi"
   ssh win "echo %CUDA_PATH_V12_5%"
   ssh zcu "sudo -n true && echo ok"
   ssh zcu "mountpoint /mnt/out"
   ```

   The results are: `ok`, the GPU table, the CUDA 12.5 folder, `ok`, and `/mnt/out is a mountpoint`.

## 3. Configure

```sh
cp local.mk.example local.mk
make help
```

Edit `local.mk`. Do not put a comment on a value line: `make` keeps the spaces before it. `make help` lists 18 targets. You can also set a variable on the command line: `make win-vivado N=2 MHZ=250`.

| Variable | Meaning | Default |
|---|---|---|
| `WIN` | SSH alias of the PC | `win` |
| `WIN_DIR` | Work folder on the PC. Use forward slashes. Keep the path short: Vivado fails with more than 260 characters. | `local.mk.example` |
| `XILINX` | Folder on the PC that has `Vivado/<XVER>` and `Vitis_HLS/<XVER>`. Use forward slashes. | `local.mk.example` |
| `XVER` | Version of Vivado and Vitis HLS | `2023.2` |
| `VCVARS` | Path of `vcvars64.bat` of Visual Studio 2017 Build Tools | `Makefile` |
| `ZCU` | SSH alias of the board | `zcu` |
| `ZCU_DIR` | Work folder on the board | `/home/xilinx/sv` |
| `ZCU_OUT` | Output folder on the board (SSD, ext4) | `/mnt/out` |
| `START` | Start time of all jobs, UTC. Use 00:00 UTC of the day after the catalog download. | `2026-12-07T00:00:00` |
| `N` | Number of lanes in the bitstream. Maximum 3. | `2` |
| `MHZ` | PL clock in MHz | `250` |
| `RUNS` | Number of repeats of each timed run | `3` |

## 4. Run the tests

### 4.1 Steps

Times marked (est.) are estimates. The other times are measured on the machines of `README.md` section 2 (Mac: M4 Max, PC: Ryzen 7 3700X and RTX 3080 Ti, board: ZCU104).

| # | Command | Machine | What it does | Time |
|---|---|---|---|---|
| 1 | `make setup` | Mac | Installs `uv` and Rust (if missing) and the Python packages. Builds `svcpu`. | 5 min (est.) |
| 2 | `make data` | Mac | Downloads the current CelesTrak catalog and the ground stations. Makes `data/masks.json` (empty: 5 degrees for all stations) and `runs/masks_test.json`. | 1 min (est.) |
| 3 | `make jobs` | Mac | Makes the inputs of the 5 jobs. Runs P2 on each job. Makes the golden `ref.npy` of small and full100. | 20 min (est.): full100 golden 10 min, P2 on full 4 min |
| 4 | `make test` | Mac | Runs `pytest`. It also runs the CUDA and PYNQ code on the Mac CPU (logic only). | 1 min (16 tests) |
| 5 | `make bench-mac` | Mac | Times P2 and P3 on d1 and full. Times P1 on full100. | 22 min |
| 6 | `make win-setup` | PC | Sends the code and the job inputs. Installs Rust and `uv`. Builds `svcpu.exe`. | 10 min (est.) |
| 7 | `make win-cuda` | PC | Builds `svcuda.exe` and `svcuda_sync.exe`. Runs small. Times d1, full100, and full, to a file and to `NUL` (no disk). Records the GPU power. | 10 min (est.) |
| 8 | `make win-cpu` | PC | Times P2 on d1 and full. Times P1 on full100. | 1.5 hours |
| 9 | `make win-hls` | PC | Vitis HLS: C simulation, synthesis, co-simulation, IP export. | 3.1 hours (synthesis 85 min, co-simulation 99 min) |
| 10 | `make win-vivado N=2 MHZ=250` | PC | Vivado: block design with N lanes, then the bitstream. | 69 min (N = 1), 2 hours (N = 2) |
| 11 | `make zcu-cpu-setup` | Board | Sends the code and the catalog. Installs Rust and `uv` in `ZCU_SRC/.cache`. Builds `svcpu`. | 30 min (est.) |
| 12 | `make zcu-cpu` | Board | P2 on small, d1 (`RUNS` times), and full (one time). P1 on full100. On the 4 Cortex-A53 cores. | 7.6 hours (P2 full 2.6 hours, P1 full100 4 hours) |
| 13 | `make zcu-copy` | Board | Copies the bitstream, the host program, and the job inputs. | 2 min (est.) |
| 14 | `make zcu-run` | Board | Checks the registers. Runs small. Times d1 and full. Records the board power. | 15 min (N = 1), 10 min (N = 2) |
| 15 | `make cmp` | Mac | Compares every output with its reference. | 10 min (est.) |

### 4.2 Commands

Run these commands in this order. The last command starts the long HLS job in the background (`caffeinate -i` keeps the Mac awake):

```sh
make setup
make data
make jobs
make test
make bench-mac
make win-setup
make win-cuda
make win-cpu
nohup caffeinate -i make win-hls > /dev/null 2>&1 &
```

`make data` downloads the catalog of today. The catalog changes each day, so your satellite and pass counts are different from `README.md`. Download the catalog one time only: `fetch` stops if the file is less than 2 hours old.

- Run `make win-sync` again each time the code changes. `win-setup` runs it.
- Wait one minute. Then read the log (`tail -3 runs/hls.log`). The run is complete when the last line is `exit 0`. If the number is not 0, read the log.
- If the log stops with no `exit` line, the Mac slept or the network stopped. Run the step again.
- If the last line is `exit 255`, the SSH link stopped. The job on the PC can continue. Check it with `ssh win "tasklist | findstr /I vivado vitis_hls xsim"`. When the job ends, copy the files with the `scp` line of the target. Do not start the step again while the job runs.
- Choose N (section 4.3). Then make the bitstream. Wait for `exit 0` in `runs/vivado.log`:

  ```sh
  nohup caffeinate -i make win-vivado N=2 MHZ=250 > /dev/null 2>&1 &
  ```

- If the log has `timing is not met`, run the step again with `MHZ=200`.

On the board and on the Mac:

```sh
make zcu-cpu-setup
nohup caffeinate -i make zcu-cpu > runs/make_zcu_cpu.log 2>&1 &
make zcu-copy
make zcu-run      # after zcu-cpu is complete
make cmp
```

### 4.3 Choose N

Read one lane in `runs/sv_hls_csynth.rpt`. For each resource, calculate: lanes = floor(0.85 x total / use of one lane). N is the smallest of the 4 results, but not more than 3.

Totals on the XCZU7EV: DSP 1,728. LUT 230,400. BRAM 312. URAM 96.

The HLS report over-estimates LUT and FF about 2 times (one lane: HLS 64 % LUT, after place and route 35.8 %). If you have `runs/utilization.rpt` of a 1-lane build, use its numbers for LUT and FF.

### 4.4 Order and parallel runs

| Rule | Reason |
|---|---|
| Run `win-setup` first. Run `win-hls` before `win-vivado`. Run `win-vivado` before `zcu-copy`. Run `zcu-copy` before `zcu-run`. | Each step uses the files of the step before. |
| Run `bench-mac` alone on the Mac. Do not run `jobs`, `test`, or `cmp` at the same time. | The timing is not clean. |
| Do not run two of `win-cuda`, `win-cpu`, `win-hls`, and `win-vivado` at the same time. | The CPU and GPU load of the PC changes the timing. |
| Do not run `zcu-run` twice at the same time. Do not run `zcu-cpu` and `zcu-run` at the same time. | There is one board. The CPU load changes the timing of the host program. |

The Mac, the PC, and the board are different machines. You can run one target on each machine at the same time. For example, run `win-vivado` on the PC and `bench-mac` on the Mac. The `win-` and `zcu-` targets use only a little Mac CPU for `ssh` and `scp`.

## 5. Where the results are

All files are in `runs/`.

| File | Content | How to read it |
|---|---|---|
| `bench_mac.txt` | Mac times: `mac P2 d1 real 14.80` | One line for each run. The `README.md` table uses runs 2 and 3. |
| `bench_win_cuda.txt` | P4 times: `win svcuda d1 file 1.19`, `win svcuda_sync d1 NUL 0.75` | `file` is the end-to-end time. `NUL` is the compute time (no disk write). |
| `bench_win_cpu.txt` | PC times of P2 and P1 | One line for each run, in seconds. |
| `bench_zcu_cpu.txt` | Board CPU times: `real` lines (d1 x `RUNS`, full, full100 P1) and the `passes` lines | The order of the lines is the order in `zcu-cpu`. |
| `bench_zcu.txt` | Board times: `lanes` and `real` lines | The `real` line of the run to `/dev/null` is the compute time. |
| `gpu_power.csv` | Time, GPU power (W), GPU load (%) each 200 ms | Use the lines where the load is more than 0 for the average power. |
| `zcu_power.txt` | Time (epoch seconds) and power of the 12 V input of the board, in microwatts, each 0.5 s | Divide by 10^6 for watts. Use the lines in the time of the run. |
| `hls.log`, `vivado.log` | Logs of `win-hls` and `win-vivado` | The last line must be `exit 0`. |
| `sv_hls_csynth.rpt` | HLS synthesis report | Loop `pos`: II = 2. Loops `scan`, `bits`, `store`: II = 1. Clock estimate: 4.0 ns or less. `tin` and `tmb`: 16 URAM. One lane: 40 % or less of DSP, LUT, BRAM, and URAM. |
| `timing.rpt`, `utilization.rpt` | Timing and resources of the bitstream | WNS must be 0 or more. `timing.rpt` shows the real clock. |

`runs/` and `data/` are not in Git (`.gitignore`). Do not commit or publish them. A pass list comes from catalog data. The rules for catalog data are in the plan, section 10.1.

## 6. If a step fails

| Sign | Cause | Action |
|---|---|---|
| `ssh` asks for a password, or `sudo` asks for a password on the board | The key or the `sudo` rule is not set | Do tutorial section 1.3 (PC) or 4.3 (board). |
| `ssh` stops or is refused | The address changed, or the SSH server is off | Check `HostName` in `~/.ssh/config`. Start the SSH server. |
| `build.bat` cannot find `vcvars64.bat` | Visual Studio is in a different folder | Change the path in `cuda/build.bat` and in `VCVARS`. |
| `nvcc` is not found, or `compute_86` is not supported | `CUDA_PATH_V12_5` is not set, or an old CUDA is used | Do the check command of section 2.2. |
| The log shows `BD 41-1356` ("not assigned into address space") or `BD 41-2909` (SmartConnect "contents undefined") | The decimal sign of the SSH user is not `.` | Do the region step of section 2.1. Run `win-vivado` again. |
| `bd.tcl` stops at `board_part` | The ZCU104 board files are not installed | Install them with Vivado. |
| `zcu-run` is slow or cannot write to `ZCU_OUT` | The SSD is not mounted | Run `mountpoint /mnt/out` on the board. Check `/etc/fstab`. |
| The register list has other names | The HLS names changed | Do tutorial section 4.5. |
| A board target does not end, but the board is idle (`ssh zcu uptime` shows a load near 0) | The network stopped during the run. The job on the board ended, but the `ssh` on the Mac waits on a dead link. | Find the output file on the board and its time (`stat`). Stop the `ssh` process of that run on the Mac (`ps`, `kill`). `make` then goes on to the next command. |
| `cmp` prints `'ok': False` | A bug, or the files are from different runs | Do not change the limits. Remove `runs/`. Make the files again with the same `START` and catalog. |
| `cmp` runs out of memory | A full output needs about 40 B for each pass and each file | Close other programs. Use a Mac with more memory. |

More failure tables: tutorial sections 2.4, 3.4, and 4.2.
