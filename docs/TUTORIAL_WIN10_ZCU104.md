# Tutorial: run P4 (CUDA, Win10) and P5 (FPGA, ZCU104)

| Item | Value |
|---|---|
| Parent | [`impl/IMPLEMENTATION_PLAN.md`](impl/IMPLEMENTATION_PLAN.md) sections 5.2, 5.3, 9.2, 9.3, 12. If this tutorial and the plan are different, this tutorial is correct for this repository. |
| Milestones | M5 (CUDA), M7 (HLS synthesis and co-simulation), M8 (bitstream and board), M9 (full job) |
| Writing standard | ASD-STE100 structure rules (unofficial). |

## 0. Before you start

### 0.1 What is done on the Mac

- P2 (Rust CPU), P3 (Metal), and the P5 HLS C simulation agree with the golden reference.
- `pytest` also runs the code of the two other machines on the Mac CPU:
  - `test_cuda_emu` compiles `cuda/svcuda.cu` with `cuda/mock/cuda_emu.h` (a CPU stand-in for the CUDA runtime) and runs it.
  - `test_fpga_host` runs `fpga/pynq/svfpga.py` with `fpga/pynq/mock/pynq.py` (a stand-in for PYNQ). Each mock lane runs the HLS kernel in C simulation.
- These tests check the logic. They do not check the NVIDIA compiler, Vitis HLS, Vivado, or the board. This tutorial does those checks.

### 0.2 Names in this tutorial

The root `Makefile` runs the same steps (`make help` lists the targets). `docs/REPRODUCE_TESTS.md` lists the order. The `Makefile` reads the machine values from `local.mk` (template: `local.mk.example`).

| Name | Meaning |
|---|---|
| Mac | The machine where you edit code and run `python -m sv`. |
| `win` | The Win10 PC, as a host name in `~/.ssh/config` on the Mac. |
| `zcu` | The ZCU104 board, as a host name in `~/.ssh/config` on the Mac. |
| `C:\OrbManiac` | The work copy on the PC. It is not a git clone: the Mac sends the files with `git archive` (step 1.3). It is `WIN_DIR` in `local.mk` (default `C:/OrbManiac`). If you use another folder, change the commands. Keep the path short: Vivado fails with paths of more than 260 characters. |
| `/home/xilinx/sv` | The work folder on the board. |
| `/mnt/out` | The output drive on the board (USB 3 SSD, ext4, step 4.3). |

Tested setup (2026-12-08). Use these values. Do not use other versions from memory or from the plan.

| Machine | Value |
|---|---|
| Mac | Apple M4 Max, macOS 26, `uv`, Rust `cargo`. |
| PC | Windows 10 22H2 (19045), RTX 3080 Ti, NVIDIA driver 610.88, Visual Studio 2017 Build Tools (MSVC 14.16), CUDA 12.5, AMD Vivado and Vitis HLS **2023.2**. The SSH shell is `cmd.exe`. |
| Board | ZCU104, PYNQ 4.0.0 image (Ubuntu 24.04, kernel 6.12.40), 2 GB PS DDR4, CMA 512 MB, SD card 119 GB, Samsung T7 500 GB on USB 3. |

### 0.3 Rules

1. Edit code only on the Mac. The PC and the board only build and run.
2. Run `python -m sv` commands in `py/` on the Mac. Their paths start with `../`.
3. Run `scp` and `ssh` commands in the repository root on the Mac, unless the step says `py/`.
4. Do not copy `data/` or Space-Track data to a public place (plan section 10.1).
5. If a command can run for more than 10 min, start it with `nohup` and a log file. Then read the last line of the log.

### 0.4 Make the jobs on the Mac (one time)

Do this in `py/`. Use the same `START` as the other jobs (00:00 UTC of the day after the catalog download).

```sh
export START=2026-12-07T00:00:00
uv run python -m sv prep --cat ../data/catalog.json --masks ../runs/masks_test.json --start $START --days 1 --every 50 --out ../runs/small
uv run python -m sv ref --cat ../data/catalog.json --masks ../runs/masks_test.json --out ../runs/small
uv run python -m sv prep --cat ../data/catalog.json --masks ../data/masks.json --start $START --days 1 --out ../runs/d1
uv run python -m sv prep --cat ../data/catalog.json --start $START --days 0.004 --every 500 --out ../runs/cosim
(cd ../rust && cargo build --release)
../rust/target/release/svcpu ../runs/small ../runs/small/pass.bin
../rust/target/release/svcpu ../runs/d1 ../runs/d1/pass.bin
../rust/target/release/svcpu ../runs/cosim ../runs/cosim/pass.bin 200
```

Check: the `cosim` line of `prep` must show `'n_grp': 1`, `'n_band': 1`, and `n_sat` ≤ 64. If `n_sat` is more than 64, use `--every 1000`.

If the folders exist already, do not make them again.

---

## 1. Win10 PC: one-time setup (person at the PC)

### 1.1 Install the tools

Install in this order. Keep these versions. Do not update them during the project (plan risk R17).

| # | Tool | Version | Note |
|---|---|---|---|
| 1 | Windows 10 | 22H2 | Check: `winver` |
| 2 | NVIDIA driver | 610.88 | Check: `nvidia-smi` shows the RTX 3080 Ti |
| 3 | Visual Studio 2017 Build Tools | 15.9 (MSVC 14.16) | In `C:\Program Files (x86)\Microsoft Visual Studio\2017\BuildTools`, workload "Desktop development with C++". CUDA 12.5 accepts it with a deprecation warning. |
| 4 | CUDA Toolkit | 12.5 | Folder: `%CUDA_PATH_V12_5%`. CUDA 10.2 is also installed and is first in `PATH`; it has no `sm_86`. `cuda\build.bat` calls the 12.5 `nvcc` by its full path. |
| 5 | Git | not needed on the PC | The Mac sends the files with `git archive`. Windows 10 has `tar.exe`. |
| 6 | AMD Vivado and Vitis HLS | **2023.2** | In `C:\Xilinx` (`C:\Xilinx\Vivado\2023.2`, `C:\Xilinx\Vitis_HLS\2023.2`). This folder is `XILINX` in `local.mk` (default `C:/Xilinx`). If you use another folder, change the commands. Devices "Zynq UltraScale+ MPSoC". The free Standard license gives synthesis for the XCZU7EV. |
| 7 | ZCU104 board files | `xilinx.com:zcu104:part0:1.1` | Installed with Vivado: `C:\Xilinx\Vivado\2023.2\data\xhub\boards\XilinxBoardStore\boards\Xilinx\zcu104\1.1`. |

Other Visual Studio folders on this PC have no C++ compiler: `...\2019` is empty, and Visual Studio 2022 Community has no C++ workload. If you use a different Visual Studio, change the `vcvars64.bat` path in `cuda\build.bat`.

### 1.2 Enable SSH on the PC

Open PowerShell as administrator. Type:

```powershell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType 'Automatic'
```

Keep `cmd.exe` as the default SSH shell. The commands in this tutorial use `cmd.exe` syntax.

Set the region format of the SSH user to English (United States). Log in as the SSH user and type `powershell -Command "Set-Culture en-US"`. Then make sure that `reg query "HKCU\Control Panel\International" /v sDecimal` shows `.`. With a comma as the decimal sign, Vivado 2023.2 does not run the IP scripts of the block design: `bd.tcl` then gives no address to the lanes (step 4.2). The setting is for each user.

### 1.3 Connect the Mac to the PC (person at the Mac)

1. Add the PC to `~/.ssh/config` on the Mac. Replace `<PC address>` and `<Windows user>` with your values:
   ```text
   Host win
     HostName <PC address>
     User <Windows user>
     IdentityFile ~/.ssh/id_ed25519
   ```
2. Copy the public key of the Mac to the PC:
   - Administrator account: append it to `C:\ProgramData\ssh\administrators_authorized_keys`. Then, in PowerShell as administrator: `icacls C:\ProgramData\ssh\administrators_authorized_keys /inheritance:r /grant "Administrators:F" /grant "SYSTEM:F"`.
   - Standard account: append it to `C:\Users\<name>\.ssh\authorized_keys`.
3. Check: `ssh win "echo ok"` prints `ok` and asks for no password.
4. Make the work folder and send the files. Do this in the repository root on the Mac. Do it again each time the code changes (steps 2.1 and 3.1):
   ```sh
   ssh win "mkdir C:\OrbManiac"
   T=$(git stash create); git archive --format=tar ${T:-HEAD} | ssh win "tar -xf - -C C:/OrbManiac"
   ssh win "mkdir C:\OrbManiac\runs"
   ```
   - `git stash create` adds the changes that are not committed. It does not change the repository. With no changes, `HEAD` is sent.
   - Give each `mkdir` its own `ssh` command. In `cmd.exe`, a line such as `mkdir X 2>nul & tar ...` failed. If the folder exists, `mkdir` prints an error. Ignore it.
   - There is no `git push` and no clone on the PC.

---

## 2. M5: P4 CUDA on the PC

### 2.1 Build and run

On the Mac, in the repository root:

```sh
T=$(git stash create); git archive --format=tar ${T:-HEAD} | ssh win "tar -xf - -C C:/OrbManiac"
ssh win "mkdir C:\OrbManiac\runs\small C:\OrbManiac\runs\d1"
for j in small d1; do scp runs/$j/job.bin runs/$j/sat.bin runs/$j/grp.bin runs/$j/tab.bin runs/$j/meta.json win:C:/OrbManiac/runs/$j/; done
ssh win "C:\OrbManiac\cuda\build.bat"
ssh win "C:\OrbManiac\cuda\svcuda.exe C:\OrbManiac\runs\small C:\OrbManiac\runs\small\pass_cuda.bin"
for i in 1 2 3; do ssh win 'powershell -Command "(Measure-Command { C:\OrbManiac\cuda\svcuda.exe C:\OrbManiac\runs\d1 C:\OrbManiac\runs\d1\pass_cuda.bin }).TotalSeconds"'; done
scp win:C:/OrbManiac/runs/small/pass_cuda.bin runs/small/
scp win:C:/OrbManiac/runs/d1/pass_cuda.bin runs/d1/
```

`build.bat` prints `nvcc warning : nvcc support for Microsoft Visual Studio 2017 and earlier has been deprecated`. This is correct for this PC.

### 2.2 Compare

In `py/`:

```sh
uv run python -m sv cmp ../runs/small/pass_cuda.bin ../runs/small/ref.npy
uv run python -m sv cmp ../runs/d1/pass_cuda.bin ../runs/d1/pass.bin
```

### 2.3 Accept

1. The two `cmp` commands print `'ok': True`.
2. Write the second and third times of the 1-day job into `README.md`. The estimate is 0.2 s to 0.5 s.

### 2.4 If a step fails

| Sign | Cause | Action |
|---|---|---|
| `build.bat` cannot find `vcvars64.bat` | Visual Studio is in a different folder | Change the path in `cuda\build.bat`. |
| `nvcc` is not found, or `nvcc fatal : Unsupported gpu architecture 'compute_86'` | `CUDA_PATH_V12_5` is not set, or CUDA 10.2 was used | Check: `ssh win "echo %CUDA_PATH_V12_5%"` prints the CUDA 12.5 folder. Do not call `nvcc` without the full path: `where nvcc` finds 10.2 first. |
| The `.ptx` file has `mul.f64` with the constant `0d3BF921FB54442D19` | This is the slow path of the CUDA `sinf`/`cosf` for arguments larger than about 10^5. Our angles are near ±π, so it does not run. | No action. It is not risk R11. |
| The display turns black for 2 s and the run fails | A launch was longer than the Windows TDR limit | Give a smaller launch block: `svcuda.exe IN_DIR OUT_FILE 43200`. Do not change the TDR registry value. |
| The 1-day job takes more than 2 s | A `double` operation in the kernel (risk R11) | Run `nvcc -ptx -arch=sm_86 svcuda.cu` in `cuda`. Search the `.ptx` file for `f64`. Find the `double` expression in `core/sgp4vis.h`. |
| `cmp` fails | A bug | Do not change the test limits. Run `pytest -k cuda_emu` on the Mac. If it passes, the cause is in the CUDA compiler path, not in the logic. |

Do not use `-use_fast_math`.

---

## 3. M7: HLS synthesis and co-simulation on the PC

### 3.1 Run Vitis HLS

On the Mac, in the repository root:

```sh
T=$(git stash create); git archive --format=tar ${T:-HEAD} | ssh win "tar -xf - -C C:/OrbManiac"
ssh win "if exist C:\OrbManiac\fpga\hls\job rmdir /s /q C:\OrbManiac\fpga\hls\job"
scp -r runs/cosim win:C:/OrbManiac/fpga/hls/job
nohup caffeinate -i sh -c "ssh -o ServerAliveInterval=60 win 'C:\Xilinx\Vitis_HLS\2023.2\settings64.bat && cd /d C:\OrbManiac\fpga\hls && vitis_hls -f run_hls.tcl'; echo exit \$?" > runs/hls.log 2>&1 &
```

The script does C simulation, synthesis, co-simulation, and IP export. Read the log:

```sh
tail -3 runs/hls.log
```

- The run is complete when the last line starts with `exit`. `exit 0` is a run with no error.
- If the log stops with no `exit` line, the Mac slept or the network stopped. Do the step again.
- Version 2023.2 has no `vitis-run`. Use `vitis_hls -f run_hls.tcl`, as above.

Monitor the run. The run is in batch mode, so it has no window. Use one of these:

| Where | How |
|---|---|
| Mac | `tail -f runs/hls.log` (Ctrl+C stops the view, not the run). |
| PC | PowerShell: `Get-Content C:\OrbManiac\fpga\hls\vitis_hls.log -Wait -Tail 20` |
| PC, after the run | Vitis HLS GUI: File → Open Project → `C:\OrbManiac\fpga\hls\sv_prj`. Read the Synthesis Report (II, clock, DSP, LUT, BRAM, URAM), the Schedule Viewer, and the Dataflow Viewer (`pos` → `scan` → `bits` → `edge` → `store`). |

- Do not open the project in the GUI while the run continues. The GUI can lock or change the project files, and the run can fail.
- The run has 4 stages, in this sequence: `csim_design` (seconds), `csynth_design` (the longest: the schedule of the `pos` loop takes many minutes with no new log line), `cosim_design`, `export_design`. Each stage writes `Finished Command <stage>` to the log.
- If the log has no new line for a long time, make sure that the run is not stopped: `ssh win "wmic process where name='vitis_hls.exe' get UserModeTime"`. Do this two times, 30 s apart. If the value increases, the run continues.

### 3.2 Copy and compare

```sh
scp win:C:/OrbManiac/fpga/hls/job/pass_csim.bin win:C:/OrbManiac/fpga/hls/job/pass_cosim.bin runs/cosim/
scp win:C:/OrbManiac/fpga/hls/sv_prj/sol/syn/report/sv_hls_csynth.rpt runs/
cd py
uv run python -m sv cmp ../runs/cosim/pass_csim.bin ../runs/cosim/pass.bin
uv run python -m sv cmp ../runs/cosim/pass_cosim.bin ../runs/cosim/pass_csim.bin
cd ..
```

### 3.3 Accept

Read `runs/sv_hls_csynth.rpt`.

1. The two `cmp` commands print `'ok': True`. The second prints 100.0 for the two percentages.
2. The loop in `pos` has II = 2.
3. The loops in `scan`, `bits`, and `store` have II = 1.
4. The estimated clock period is not more than 4.0 ns.
5. `tin` and `tmb` use 16 URAM.
6. One lane uses not more than 40 % of the DSP, LUT, BRAM, and URAM.
7. Write the II of each loop, the clock period, DSP, LUT, BRAM, and URAM into `README.md`.

### 3.4 If a step fails

| Sign | Cause | Action |
|---|---|---|
| `csim_design` stops with a segmentation fault before the first output | The stack is too small for `tin` and `tmb` (0.5 MB) (R18) | Add `-ldflags {-Wl,--stack,16777216}` to `csim_design` and `cosim_design` in `run_hls.tcl`. |
| Synthesis error | Vitis HLS does not accept a construct (R12) | Correct the construct. Then on the Mac run the C simulation of plan section 7.8 again. It must give the same output as before. |
| `scan` has II = 2 | The loop path is too long (R1) | Read the path in the report. Make it shorter. Do not change the math. |
| More than 40 % of DSP or LUT | One lane is too large (R2) | Change `#pragma HLS PIPELINE II=2` in `pos` to `II=3`. |
| `tin` or `tmb` is in BRAM | R3 | Change them to `ap_uint<128>` arrays and remove the two `ARRAY_RESHAPE` pragmas. Keep them local, with no initializer. |
| Co-simulation runs for more than 1 hour | The job is too large (R13) | Make a smaller job on the Mac: `--every 2000 --days 0.002`. Do section 0.4 and step 3.1 again. |

---

## 4. M8: bitstream (PC) and board run (ZCU104)

### 4.1 Calculate the number of lanes N

Use the values of one lane from `runs/sv_hls_csynth.rpt`. For each resource: lanes = floor(0.85 × total / use of one lane).

| Resource | Total on XCZU7EV |
|---|---|
| DSP | 1,728 |
| LUT | 230,400 |
| BRAM | 312 |
| URAM | 96 |

N is the smallest of the 4 results, but not more than 3.

### 4.2 Make the bitstream

On the Mac, in the repository root. This example uses N = 2 and 250 MHz. The run takes 1 to 3 hours (estimate).

```sh
nohup caffeinate -i sh -c "ssh -o ServerAliveInterval=60 win 'C:\Xilinx\Vivado\2023.2\settings64.bat && cd /d C:\OrbManiac\fpga\vivado && vivado -mode batch -source bd.tcl -tclargs 2 250'; echo exit \$?" > runs/vivado.log 2>&1 &
tail -3 runs/vivado.log
```

When the last line is `exit 0`, copy the files:

```sh
scp win:C:/OrbManiac/fpga/vivado/sv.bit win:C:/OrbManiac/fpga/vivado/sv.hwh win:C:/OrbManiac/fpga/vivado/timing.rpt win:C:/OrbManiac/fpga/vivado/utilization.rpt runs/
```

| Sign | Action |
|---|---|
| The log shows `timing is not met` (R4) | Run step 4.2 again with `200` in place of `250`. The PS then gives about 187.5 MHz. `timing.rpt` shows the real clock. |
| The log shows `BD 41-1356` ("not assigned into address space") or `BD 41-2909` (SmartConnect "contents undefined") | The decimal sign of the SSH user is not `.`. Do the region step in section 1.2. Then run step 4.2 again. |
| `bd.tcl` stops at `board_part` (R14) | Install the ZCU104 board files (section 1.1, row 7). |
| The last line is a different `exit` number | Read `runs/vivado.log`. |

### 4.3 Prepare the board (person at the board, one time)

The tested board has the PYNQ **4.0.0** ZCU104 image. PYNQ 4.0 is built with Vivado 2025.2, but it loads the bitstream of step 4.2 (Vivado 2023.2): step 4.5 checks this. Do not install PYNQ v3.1 for this tutorial.

1. Download the ZCU104 PYNQ 4.0 image from https://www.pynq.io/boards.html.
2. Write the image to a micro-SD card of 16 GB or more. Use balenaEtcher.
3. Set switch SW6 for SD boot: DIP 1 = ON. DIP 2, 3, 4 = OFF.
4. Put the card in the board. Connect Ethernet to your router. Connect the power. Set the power switch to ON.
5. Find the board address in the client list of the router (host name `pynq`). The address can change (DHCP).
   - With a direct cable to the PC, the board address is 192.168.2.99. Set the PC network adapter to 192.168.2.1.
6. On the Mac, add the board to `~/.ssh/config`. Replace `<board address>` with the address of step 5:
   ```text
   Host zcu
     HostName <board address>
     User xilinx
     IdentityFile ~/.ssh/id_ed25519
   ```
7. Run `ssh-copy-id zcu` in a normal Mac terminal. Type the default password `xilinx` yourself. (`! ssh-copy-id zcu` in Claude Code fails: it cannot read a password.)
8. Permit `sudo` with no password for the user `xilinx`. Then no command line has a password:
   ```sh
   ssh zcu
   echo 'xilinx ALL=(ALL) NOPASSWD: ALL' | sudo tee /etc/sudoers.d/xilinx
   sudo chmod 440 /etc/sudoers.d/xilinx
   passwd                 # change the default password if other persons use the network
   exit
   ```
9. Connect a fast drive for the output: a USB 3 SSD (tested: Samsung T7 500 GB). The board kernel has no exFAT and no FUSE, so format the drive to ext4. **This erases the drive.** First check that `/dev/sda` is the SSD, not the SD card (`mmcblk0`):
   ```sh
   ssh zcu 'lsblk -o NAME,SIZE,TRAN,MODEL /dev/sda'
   ssh zcu 'sudo mkfs.ext4 -q -F -L T7 /dev/sda1 && sudo mkdir -p /mnt/out'
   ssh zcu 'echo "UUID=$(sudo blkid -s UUID -o value /dev/sda1) /mnt/out ext4 defaults,noatime,nofail,x-systemd.device-timeout=5 0 2" | sudo tee -a /etc/fstab && sudo systemctl daemon-reload && sudo mount /mnt/out && sudo chown xilinx:xilinx /mnt/out'
   ```
   - `nofail`: the board starts also with no SSD.
   - Measured with `dd` (1 GiB, direct I/O): T7 write 96.5 MB/s, read 355 MB/s. SD card write 19.6 MB/s, read 21.9 MB/s.
   - The SSD cannot replace the SD card for boot: the ZynqMP boot ROM does not read USB drives.

### 4.4 Copy the files to the board

```sh
ssh zcu 'mkdir -p sv/small sv/d1'
scp runs/sv.bit runs/sv.hwh fpga/pynq/svfpga.py zcu:sv/
scp runs/small/job.bin runs/small/sat.bin runs/small/grp.bin runs/small/tab.bin zcu:sv/small/
scp runs/d1/job.bin runs/d1/sat.bin runs/d1/grp.bin runs/d1/tab.bin zcu:sv/d1/
```

Do not copy `fpga/pynq/mock/`. The board has the real PYNQ.

### 4.5 First run

PYNQ needs root and its virtual environment. `sudo bash -lc` gives the two.

```sh
ssh zcu 'grep -i cma /proc/meminfo'
echo "from pynq import Overlay; print(Overlay('sv.bit').sv_hls_0.register_map)" | ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 -'"
ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py small small/pass_fpga.bin'"
```

The register printout must have these names: `CTRL`, `job_1`, `job_2`, `sat_1`, `sat_2`, `grp_1`, `grp_2`, `tab_1`, `tab_2`, `recs_1`, `recs_2`, `s0`, `s1`, `g`, `k0`, `k1`, `cap`, `n_out`.

- If a name is different (R5), change the name in the `put()` calls of `svfpga.py` on the Mac. Do the same change in `fpga/pynq/mock/pynq.py`. Run `pytest -k fpga_host` on the Mac. Then copy `svfpga.py` again.
- If `allocate` fails (R16), use a smaller `cap` and `chunk`: `run(d, out, cap=1 << 20, chunk=512)`.

### 4.6 Measure the 1-day job

```sh
for i in 1 2 3; do ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py d1 /dev/null'"; done              # compute time
ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py d1 /mnt/out/pass_fpga.bin'"                               # end-to-end time
scp zcu:sv/small/pass_fpga.bin runs/small/
scp zcu:/mnt/out/pass_fpga.bin runs/d1/
cd py
uv run python -m sv cmp ../runs/small/pass_fpga.bin ../runs/small/ref.npy
uv run python -m sv cmp ../runs/d1/pass_fpga.bin ../runs/d1/pass.bin
cd ..
```

### 4.7 Accept

1. `bd.tcl` completed with no error. `runs/timing.rpt` shows WNS ≥ 0.
2. The two `cmp` commands print `'ok': True`.
3. `README.md` has the compute time and the end-to-end time of the 1-day job, N, and the clock.

---

## 5. M9: full job on all platforms

The Mac part is done: `runs/full` (15 days, all LEO) and `runs/full100` (1 % sample with a golden reference). See `README.md`.

1. Copy the two job folders. Do this before a backend writes into them on the other machine:
   ```sh
   ssh win "mkdir C:\OrbManiac\runs\full C:\OrbManiac\runs\full100"
   for j in full full100; do scp runs/$j/job.bin runs/$j/sat.bin runs/$j/grp.bin runs/$j/tab.bin runs/$j/meta.json win:C:/OrbManiac/runs/$j/; done
   ssh zcu 'mkdir -p sv/full sv/full100'
   for j in full full100; do scp runs/$j/job.bin runs/$j/sat.bin runs/$j/grp.bin runs/$j/tab.bin zcu:sv/$j/; done
   ```
2. P4: run `svcuda.exe` on `full100` and on `full` (3 times, `Measure-Command` as in step 2.1). Copy the outputs to the Mac.
3. P5: run `svfpga.py full100 /mnt/out/full100.bin` and `svfpga.py full /mnt/out/full.bin`. Also run `svfpga.py full /dev/null` for the compute time. Copy the outputs to the Mac.
4. Compare in `py/`:
   ```sh
   uv run python -m sv cmp ../runs/full100/pass_cuda.bin ../runs/full100/ref.npy
   uv run python -m sv cmp ../runs/full100/pass_fpga.bin ../runs/full100/ref.npy
   uv run python -m sv cmp ../runs/full/pass_cuda.bin ../runs/full/pass.bin
   uv run python -m sv cmp ../runs/full/pass_fpga.bin ../runs/full/pass.bin
   ```
   `cmp` of two full outputs needs about 40 B of memory for each pass and each file. If the Mac has too little free memory, compare 15 jobs of 1 day.
5. Measure the power of each machine with a wall power meter (plan section 8.4): idle power for 1 min, then the power each 10 s during the run.
6. Accept: all `cmp` commands print `'ok': True`. `README.md` has, for each platform: compute time, end-to-end time, wall power, passes, and output size.
