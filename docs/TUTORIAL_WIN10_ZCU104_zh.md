# 教程：运行 P4（CUDA，Win10）和 P5（FPGA，ZCU104）

| 项目 | 内容 |
|---|---|
| 上级文档 | [`impl/IMPLEMENTATION_PLAN.md`](impl/IMPLEMENTATION_PLAN.md) 第 5.2、5.3、9.2、9.3、12 节。如果本教程和计划不同，以本教程为准。 |
| 英文原版 | [`TUTORIAL_WIN10_ZCU104.md`](TUTORIAL_WIN10_ZCU104.md)。两个版本的命令完全相同。 |
| 里程碑 | M5（CUDA）、M7（HLS 综合和协同仿真）、M8（比特流和板子）、M9（完整任务） |

## 0. 开始之前

### 0.1 Mac 上已经完成的工作

- P2（Rust CPU）、P3（Metal）和 P5 的 HLS C 仿真，结果都和标准答案（golden）一致。
- `pytest` 也在 Mac CPU 上运行另外两台机器的代码：
  - `test_cuda_emu`：用 `cuda/mock/cuda_emu.h`（CUDA 运行库的 CPU 替身）编译并运行 `cuda/svcuda.cu`。
  - `test_fpga_host`：用 `fpga/pynq/mock/pynq.py`（PYNQ 的替身）运行 `fpga/pynq/svfpga.py`。每个替身通道用 C 仿真运行 HLS 内核。
- 这些测试只检查逻辑。它们不检查 NVIDIA 编译器、Vitis HLS、Vivado 和板子。本教程做这些检查。

### 0.2 本教程中的名字

| 名字 | 意思 |
|---|---|
| Mac | 你改代码、运行 `python -m sv` 的机器。 |
| `win` | Win10 电脑。它是 Mac 上 `~/.ssh/config` 里的主机名。 |
| `zcu` | ZCU104 板子。它是 Mac 上 `~/.ssh/config` 里的主机名。 |
| `C:\OrbManiac` | 电脑上的仓库。请用短路径：路径超过 260 个字符时，Vivado 会失败。 |
| `/home/xilinx/sv` | 板子上的工作文件夹。 |
| `REPO_URL` | 本仓库远程地址的 URL。 |

### 0.3 规则

1. 只在 Mac 上改代码。电脑和板子只做编译和运行。
2. 在 Mac 的 `py/` 里运行 `python -m sv` 命令。命令里的路径以 `../` 开头。
3. 在 Mac 的仓库根目录运行 `scp` 和 `ssh` 命令。步骤写了 `py/` 时除外。
4. 不要把 `data/` 或 Space-Track 数据放到公开的地方（计划第 10.1 节）。
5. 如果一个命令可能运行超过 10 分钟，用 `nohup` 加日志文件启动它。然后读日志的最后一行。

### 0.4 在 Mac 上生成任务（只做一次）

在 `py/` 里做。`START` 要和其他任务相同（下载星表后第二天的 00:00 UTC）。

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

检查：`cosim` 那一行 `prep` 的输出必须有 `'n_grp': 1`、`'n_band': 1`，并且 `n_sat` ≤ 64。如果 `n_sat` 大于 64，改用 `--every 1000`。

如果这些文件夹已经存在，不要再生成一次。

---

## 1. Win10 电脑：一次性设置（由电脑旁边的人做）

### 1.1 安装工具

按这个顺序安装。保持这些版本。项目期间不要升级（计划风险 R17）。

| # | 工具 | 版本 | 说明 |
|---|---|---|---|
| 1 | Windows 10 | 22H2 | 检查：`winver` |
| 2 | NVIDIA 驱动 | 当前的 Game Ready 或 Studio 版 | 检查：`nvidia-smi` 显示 RTX 3080 Ti |
| 3 | Visual Studio 2022 Build Tools | 当前版 | 选择工作负载 "Desktop development with C++" |
| 4 | CUDA Toolkit | 13.x 或 12.x | 在 Build Tools 之后安装。检查：`nvcc --version` |
| 5 | Git for Windows | 当前版 | |
| 6 | AMD Vitis 统一安装包 | **2024.1** | 安装到 `C:\Xilinx`。选择 "Vitis"（它包含 Vivado 和 Vitis HLS）和器件 "Zynq UltraScale+ MPSoC"。免费的 Standard 版支持 XCZU7EV。 |
| 7 | ZCU104 板卡文件 | `xilinx.com:zcu104:part0:1.1` | 在 Vivado Tcl 控制台输入：`get_board_parts *zcu104*`。如果结果为空：Tools → Vivado Store → Boards → 安装 ZCU104。 |

费用：以上软件全部免费，不需要许可证文件。下载 AMD 工具需要一个免费的 AMD 账号。不要安装比 2024.1 更新的版本：PYNQ v3.1 镜像用 2024.1 制作，而且 AMD 说以后的版本会停止支持 ZCU104 base platform。

要准备的硬件：一张 16 GB 或更大的 micro-SD 卡、一个 USB 3 SSD、一根网线。M9 测功耗时还要一个墙插功率计。

如果 Visual Studio 不在 `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`，请改 `cuda\build.bat` 里 `vcvars64.bat` 的路径。

### 1.2 在电脑上打开 SSH

用管理员身份打开 PowerShell。输入：

```powershell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType 'Automatic'
```

SSH 的默认 shell 保持为 `cmd.exe`。本教程的命令都用 `cmd.exe` 语法。

### 1.3 把 Mac 连到电脑（由 Mac 旁边的人做）

1. 在 Mac 的 `~/.ssh/config` 里加入电脑：
   ```text
   Host win
     HostName <电脑地址>
     User <Windows 用户名>
   ```
2. 把 Mac 的公钥复制到电脑：
   - 管理员账号：加到 `C:\ProgramData\ssh\administrators_authorized_keys` 的末尾。
   - 普通账号：加到 `C:\Users\<名字>\.ssh\authorized_keys` 的末尾。
3. 检查：`ssh win "echo ok"` 打印 `ok`，并且不要求密码。
4. 在 Mac 上 push 仓库。然后在电脑上 clone：
   ```sh
   git push
   ssh win "git clone REPO_URL C:\OrbManiac && mkdir C:\OrbManiac\runs"
   ```

---

## 2. M5：在电脑上运行 P4 CUDA

### 2.1 编译和运行

在 Mac 的仓库根目录：

```sh
git push
ssh win "cd /d C:\OrbManiac && git pull"
scp -r runs/small runs/d1 win:C:/OrbManiac/runs/
ssh win "C:\OrbManiac\cuda\build.bat"
ssh win "C:\OrbManiac\cuda\svcuda.exe C:\OrbManiac\runs\small C:\OrbManiac\runs\small\pass_cuda.bin"
for i in 1 2 3; do ssh win 'powershell -Command "(Measure-Command { C:\OrbManiac\cuda\svcuda.exe C:\OrbManiac\runs\d1 C:\OrbManiac\runs\d1\pass_cuda.bin }).TotalSeconds"'; done
scp win:C:/OrbManiac/runs/small/pass_cuda.bin runs/small/
scp win:C:/OrbManiac/runs/d1/pass_cuda.bin runs/d1/
```

### 2.2 比较

在 `py/` 里：

```sh
uv run python -m sv cmp ../runs/small/pass_cuda.bin ../runs/small/ref.npy
uv run python -m sv cmp ../runs/d1/pass_cuda.bin ../runs/d1/pass.bin
```

### 2.3 验收

1. 两个 `cmp` 命令都打印 `'ok': True`。
2. 把 1 天任务的第 2 次和第 3 次时间写进 `README.md`。估计是 0.2 秒到 0.5 秒。

### 2.4 如果某一步失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `build.bat` 找不到 `vcvars64.bat` | Visual Studio 装在别的文件夹 | 改 `cuda\build.bat` 里的路径。 |
| 找不到 `nvcc` | CUDA 安装程序没有把它加入 `PATH` | 在电脑上注销再登录。然后检查 `nvcc --version`。 |
| 屏幕黑 2 秒，运行失败 | 一次启动超过了 Windows TDR 时间限制 | 用更小的启动块：`svcuda.exe IN_DIR OUT_FILE 43200`。不要改 TDR 注册表值。 |
| 1 天任务超过 2 秒 | 内核里有 `double` 运算（风险 R11） | 在 `cuda` 里运行 `nvcc -ptx -arch=sm_86 svcuda.cu`。在 `.ptx` 文件里搜索 `f64`。在 `core/sgp4vis.h` 里找到那个 `double` 表达式。 |
| `cmp` 失败 | 有 bug | 不要改测试的限值。在 Mac 上运行 `pytest -k cuda_emu`。如果它通过，原因在 CUDA 编译器这条路上，不在逻辑上。 |

不要用 `-use_fast_math`。

---

## 3. M7：在电脑上做 HLS 综合和协同仿真

### 3.1 运行 Vitis HLS

在 Mac 的仓库根目录：

```sh
git push
ssh win "cd /d C:\OrbManiac && git pull && if exist fpga\hls\job rmdir /s /q fpga\hls\job"
scp -r runs/cosim win:C:/OrbManiac/fpga/hls/job
nohup caffeinate -i sh -c "ssh -o ServerAliveInterval=60 win 'C:\Xilinx\Vitis\2024.1\settings64.bat && cd /d C:\OrbManiac\fpga\hls && vitis-run --mode hls --tcl run_hls.tcl'; echo exit \$?" > runs/hls.log 2>&1 &
```

这个脚本做 C 仿真、综合、协同仿真和 IP 导出。读日志：

```sh
tail -3 runs/hls.log
```

- 最后一行以 `exit` 开头时，运行结束。`exit 0` 表示没有错误。
- 如果日志停了，又没有 `exit` 行，说明 Mac 睡眠了或网络断了。再做一次这一步。
- 如果找不到 `vitis-run`，在同一个命令里改用 `vitis_hls -f run_hls.tcl`。
- 如果找不到 `settings64.bat`：运行 `ssh win "dir /s /b C:\Xilinx\settings64.bat"`。用它打印的路径。

### 3.2 复制和比较

```sh
scp win:C:/OrbManiac/fpga/hls/job/pass_csim.bin win:C:/OrbManiac/fpga/hls/job/pass_cosim.bin runs/cosim/
scp win:C:/OrbManiac/fpga/hls/sv_prj/sol/syn/report/sv_hls_csynth.rpt runs/
cd py
uv run python -m sv cmp ../runs/cosim/pass_csim.bin ../runs/cosim/pass.bin
uv run python -m sv cmp ../runs/cosim/pass_cosim.bin ../runs/cosim/pass_csim.bin
cd ..
```

### 3.3 验收

读 `runs/sv_hls_csynth.rpt`。

1. 两个 `cmp` 命令都打印 `'ok': True`。第二个命令的两个百分比都是 100.0。
2. `pos` 里的循环 II = 2。
3. `scan`、`bits`、`store` 里的循环 II = 1。
4. 估计的时钟周期不超过 4.0 ns。
5. `tin` 和 `tmb` 用 16 个 URAM。
6. 一个通道用的 DSP、LUT、BRAM、URAM 都不超过 40 %。
7. 把每个循环的 II、时钟周期、DSP、LUT、BRAM、URAM 写进 `README.md`。

### 3.4 如果某一步失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `csim_design` 在第一个输出之前因段错误（segmentation fault）停止 | 栈太小，放不下 `tin` 和 `tmb`（0.5 MB）（R18） | 在 `run_hls.tcl` 的 `csim_design` 和 `cosim_design` 上加 `-ldflags {-Wl,--stack,16777216}`。 |
| 综合出错 | Vitis HLS 不接受某个写法（R12） | 改正这个写法。然后在 Mac 上再做一次计划第 7.8 节的 C 仿真。输出必须和以前相同。 |
| `scan` 的 II = 2 | 循环路径太长（R1） | 在报告里读这条路径。把它变短。不要改数学。 |
| DSP 或 LUT 超过 40 % | 一个通道太大（R2） | 把 `pos` 里的 `#pragma HLS PIPELINE II=2` 改成 `II=3`。 |
| `tin` 或 `tmb` 放在 BRAM 里 | R3 | 把它们改成 `ap_uint<128>` 数组，并删除那两个 `ARRAY_RESHAPE` pragma。它们保持为局部变量，不加初始值。 |
| 协同仿真运行超过 1 小时 | 任务太大（R13） | 在 Mac 上生成更小的任务：`--every 2000 --days 0.002`。再做一次第 0.4 节和第 3.1 步。 |

---

## 4. M8：比特流（电脑）和板子运行（ZCU104）

### 4.1 计算通道数 N

用 `runs/sv_hls_csynth.rpt` 里一个通道的数值。对每种资源：通道数 = floor(0.85 × 总量 / 一个通道的用量)。

| 资源 | XCZU7EV 上的总量 |
|---|---|
| DSP | 1,728 |
| LUT | 230,400 |
| BRAM | 312 |
| URAM | 96 |

N 取 4 个结果里最小的那个，但不超过 3。

### 4.2 生成比特流

在 Mac 的仓库根目录。这个例子用 N = 2 和 250 MHz。运行要 1 到 3 小时（估计）。

```sh
nohup caffeinate -i sh -c "ssh -o ServerAliveInterval=60 win 'C:\Xilinx\Vivado\2024.1\settings64.bat && cd /d C:\OrbManiac\fpga\vivado && vivado -mode batch -source bd.tcl -tclargs 2 250'; echo exit \$?" > runs/vivado.log 2>&1 &
tail -3 runs/vivado.log
```

最后一行是 `exit 0` 时，复制文件：

```sh
scp win:C:/OrbManiac/fpga/vivado/sv.bit win:C:/OrbManiac/fpga/vivado/sv.hwh win:C:/OrbManiac/fpga/vivado/timing.rpt win:C:/OrbManiac/fpga/vivado/utilization.rpt runs/
```

| 现象 | 处理 |
|---|---|
| 日志显示 `timing is not met`（R4） | 把 `250` 换成 `200`，再做一次第 4.2 步。这时 PS 给出大约 187.5 MHz。`timing.rpt` 显示真实时钟。 |
| `bd.tcl` 停在 `board_part`（R14） | 安装 ZCU104 板卡文件（第 1.1 节第 7 行）。 |
| 最后一行是别的 `exit` 数字 | 读 `runs/vivado.log`。 |

### 4.3 准备板子（由板子旁边的人做，只做一次）

1. 从 https://www.pynq.io/boards.html 下载最新的 v3.1.x ZCU104 镜像。
2. 用 balenaEtcher 把镜像写到 16 GB 或更大的 micro-SD 卡上。
3. 把开关 SW6 设成 SD 启动：DIP 1 = ON。DIP 2、3、4 = OFF。
4. 把卡插进板子。用网线把板子连到路由器。接上电源。把电源开关拨到 ON。
5. 在路由器的客户端列表里找到板子的地址（主机名 `pynq`）。
   - 如果用网线直连电脑，板子地址是 192.168.2.99。把电脑网卡设成 192.168.2.1。
6. 在 Mac 的 `~/.ssh/config` 里加入板子：
   ```text
   Host zcu
     HostName <板子地址>
     User xilinx
   ```
7. 运行 `ssh-copy-id zcu`。默认密码 `xilinx` 由你自己输入。
8. 让用户 `xilinx` 使用 `sudo` 时不要密码。这样以后的命令都不需要密码：
   ```sh
   ssh zcu
   echo 'xilinx ALL=(ALL) NOPASSWD: ALL' | sudo tee /etc/sudoers.d/xilinx
   sudo chmod 440 /etc/sudoers.d/xilinx
   passwd                 # 如果别人也用这个网络，请改掉默认密码
   exit
   ```
9. 接一个快的盘来存输出：USB 3 SSD。不要把大输出写到 SD 卡上（只有 10 MB/s 到 30 MB/s）。
   ```sh
   ssh zcu 'sudo mkdir -p /mnt/out && sudo mount /dev/sda1 /mnt/out'
   ```

### 4.4 把文件复制到板子

```sh
ssh zcu 'mkdir -p sv/small sv/d1'
scp runs/sv.bit runs/sv.hwh fpga/pynq/svfpga.py zcu:sv/
scp runs/small/job.bin runs/small/sat.bin runs/small/grp.bin runs/small/tab.bin zcu:sv/small/
scp runs/d1/job.bin runs/d1/sat.bin runs/d1/grp.bin runs/d1/tab.bin zcu:sv/d1/
```

不要复制 `fpga/pynq/mock/`。板子上有真正的 PYNQ。

### 4.5 第一次运行

PYNQ 需要 root 权限和它自己的虚拟环境。`sudo bash -lc` 同时给这两样。

```sh
ssh zcu 'grep -i cma /proc/meminfo'
echo "from pynq import Overlay; print(Overlay('sv.bit').sv_hls_0.register_map)" | ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 -'"
ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py small small/pass_fpga.bin'"
```

打印出的寄存器必须有这些名字：`CTRL`、`job_1`、`job_2`、`sat_1`、`sat_2`、`grp_1`、`grp_2`、`tab_1`、`tab_2`、`recs_1`、`recs_2`、`s0`、`s1`、`g`、`k0`、`k1`、`cap`、`n_out`。

- 如果某个名字不同（R5）：在 Mac 上改 `svfpga.py` 里 `put()` 调用的名字。在 `fpga/pynq/mock/pynq.py` 里做同样的修改。在 Mac 上运行 `pytest -k fpga_host`。然后再复制一次 `svfpga.py`。
- 如果 `allocate` 失败（R16）：用更小的 `cap` 和 `chunk`：`run(d, out, cap=1 << 20, chunk=512)`。

### 4.6 测量 1 天任务

```sh
for i in 1 2 3; do ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py d1 /dev/null'"; done              # 计算时间
ssh zcu "sudo bash -lc 'cd /home/xilinx/sv && python3 svfpga.py d1 /mnt/out/pass_fpga.bin'"                               # 端到端时间
scp zcu:sv/small/pass_fpga.bin runs/small/
scp zcu:/mnt/out/pass_fpga.bin runs/d1/
cd py
uv run python -m sv cmp ../runs/small/pass_fpga.bin ../runs/small/ref.npy
uv run python -m sv cmp ../runs/d1/pass_fpga.bin ../runs/d1/pass.bin
cd ..
```

### 4.7 验收

1. `bd.tcl` 运行完成，没有错误。`runs/timing.rpt` 显示 WNS ≥ 0。
2. 两个 `cmp` 命令都打印 `'ok': True`。
3. `README.md` 里有：1 天任务的计算时间和端到端时间、N、时钟。

---

## 5. M9：所有平台跑完整任务

Mac 的部分已经完成：`runs/full`（15 天，全部 LEO 卫星）和 `runs/full100`（1 % 样本，带标准答案）。见 `README.md`。

1. 复制两个任务文件夹。要在另一台机器上的后端写入之前复制：
   ```sh
   ssh win "mkdir C:\OrbManiac\runs\full C:\OrbManiac\runs\full100"
   for j in full full100; do scp runs/$j/job.bin runs/$j/sat.bin runs/$j/grp.bin runs/$j/tab.bin runs/$j/meta.json win:C:/OrbManiac/runs/$j/; done
   ssh zcu 'mkdir -p sv/full sv/full100'
   for j in full full100; do scp runs/$j/job.bin runs/$j/sat.bin runs/$j/grp.bin runs/$j/tab.bin zcu:sv/$j/; done
   ```
2. P4：在 `full100` 和 `full` 上运行 `svcuda.exe`（3 次，像第 2.1 步一样用 `Measure-Command`）。把输出复制到 Mac。
3. P5：运行 `svfpga.py full100 /mnt/out/full100.bin` 和 `svfpga.py full /mnt/out/full.bin`。再运行 `svfpga.py full /dev/null` 得到计算时间。把输出复制到 Mac。
4. 在 `py/` 里比较：
   ```sh
   uv run python -m sv cmp ../runs/full100/pass_cuda.bin ../runs/full100/ref.npy
   uv run python -m sv cmp ../runs/full100/pass_fpga.bin ../runs/full100/ref.npy
   uv run python -m sv cmp ../runs/full/pass_cuda.bin ../runs/full/pass.bin
   uv run python -m sv cmp ../runs/full/pass_fpga.bin ../runs/full/pass.bin
   ```
   `cmp` 比较两个完整输出时，每个文件的每次过境大约要 40 B 内存。如果 Mac 的空闲内存不够，就分成 15 个 1 天任务来比较。
5. 用墙插功率计测量每台机器的功耗（计划第 8.4 节）：先测 1 分钟待机功耗，然后在运行期间每 10 秒记一次功耗。
6. 验收：所有 `cmp` 命令都打印 `'ok': True`。`README.md` 里对每个平台都有：计算时间、端到端时间、墙插功耗、过境次数、输出文件大小。
