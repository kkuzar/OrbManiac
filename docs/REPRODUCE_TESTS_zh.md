# 手工复现全部测试

本文说明如何在你自己的机器上运行本项目的全部测试。使用仓库根目录的 `Makefile`。人或 LLM 智能体都可以照着做。
相关文件：[`Makefile`](../Makefile)、[`local.mk.example`](../local.mk.example)、[`TUTORIAL_WIN10_ZCU104_zh.md`](TUTORIAL_WIN10_ZCU104_zh.md)（机器的一次性设置）、[`impl/IMPLEMENTATION_PLAN.md`](impl/IMPLEMENTATION_PLAN.md)。
英文原版：[`REPRODUCE_TESTS.md`](REPRODUCE_TESTS.md)。两个版本的代码块完全相同。写作标准：ASD-STE100 结构规则（非官方）。

所有步骤的规则：

1. 在 Mac 上，在仓库根目录运行每个 `make` 命令。不要用 `make -j`。
2. 机器相关的值（主机名、文件夹）只写在 `local.mk` 里。Git 不跟踪这个文件。
3. 不要索要、打印或保存密码。由人自己输入密码。
4. 不要公开 `data/` 和 `runs/`（第 5 节）。

## 1. 测试是什么

### 1.1 平台

| 编号 | 后端 | 机器 | 程序 |
|---|---|---|---|
| P1 | Python 标准答案（golden）：float64 的 `sgp4`，单进程 | Mac CPU 和电脑 CPU | `python -m sv ref` |
| P2 | `svcpu`：Rust 驱动和 C++ 核心 `core/cpu.cpp`，它包含 `core/sgp4vis.h`。它用全部核心（rayon）。 | Mac（ARM64）和电脑（AMD64，MSVC） | `rust/target/release/svcpu` |
| P3 | Metal，使用 MLX | Mac GPU | `python -m sv metal` |
| P4 | CUDA | 电脑 GPU（NVIDIA RTX 30 系列，`sm_86`） | `cuda/svcuda.exe` |
| P5 | FPGA：N 个通道的 Vitis HLS 内核，加 PYNQ 主机程序 | ZCU104 | `fpga/pynq/svfpga.py` |

### 1.2 任务

| 任务 | 内容（数量按 `README.md` 里的星表） | `prep` 选项 | 参照 |
|---|---|---|---|
| small | 331 颗卫星，1 天，2 个测试遮罩（`runs/masks_test.json`） | `--days 1 --every 50` | 标准答案 `ref.npy`（P1） |
| d1 | 全部 LEO 卫星，1 天 | `--days 1` | P2 的 `pass.bin` |
| cosim | 34 颗卫星，346 步。它是 HLS 协同仿真的输入。 | `--days 0.004 --every 500` | P2 的 `pass.bin` |
| full | 全部 LEO 卫星，15 天 | `--days 15` | P2 的 `pass.bin` |
| full100 | 1 % 的卫星样本，15 天 | `--days 15 --every 100` | 标准答案 `ref.npy`（P1） |

### 1.3 验收

只有当 `python -m sv cmp OUTPUT REFERENCE` 打印 `'ok': True` 时，后端才算正确。不要改测试限值。一致率约 99.9999 %。

| 任务 | 比较 | 通过条件 |
|---|---|---|
| small、full100 | 每个 `pass_*.bin` 和 `ref.npy` | `'ok': True` |
| d1、full | 每个 `pass_*.bin` 和 `pass.bin` | `'ok': True` |
| cosim | `pass_csim.bin` 和 `pass.bin`。然后 `pass_cosim.bin` 和 `pass_csim.bin`。 | `'ok': True` |
| full100 | Mac 上的 P1 和电脑上的 P1 | `P1 Mac = P1 PC: True` |
| pytest | `make test` | 全部测试通过 |

`make cmp` 对已有的文件运行全部比较。

## 2. 机器和一次性设置

### 2.1 要安装什么

| 机器 | 安装 | 详情 |
|---|---|---|
| Mac | Apple Silicon 上的 macOS。Xcode 命令行工具（`xcode-select --install`）。`uv`。Rust stable（rustup）。 | 如果没有 `uv` 和 Rust，`make setup` 会安装它们。Rust 装在仓库的 `.cache/` 里。 |
| 电脑 | Windows 10 22H2。NVIDIA RTX 30 系列 GPU 和驱动。Visual Studio 2017 Build Tools（MSVC 14.16），工作负载 "Desktop development with C++"。CUDA Toolkit 12.5。AMD Vivado 和 Vitis HLS 2023.2。ZCU104 板文件 `xilinx.com:zcu104:part0:1.1`。OpenSSH 服务器，默认 shell 是 `cmd.exe`。 | [教程](TUTORIAL_WIN10_ZCU104_zh.md) 第 1.1 到 1.3 节 |
| 板子 | ZCU104，SD 卡上有 PYNQ 4.0.0 镜像。一个 USB 3 SSD，格式为 ext4。 | [教程](TUTORIAL_WIN10_ZCU104_zh.md) 第 4.3 节 |

- Visual Studio 2017：`vcvars64.bat` 的路径在 `cuda/build.bat` 里，也在 `Makefile` 的变量 `VCVARS` 里。如果你的文件夹不同，两处都要改。`cuda/build.bat` 使用 `%CUDA_PATH_V12_5%`（CUDA 12.5）。不要用其他 CUDA 版本。
- Vivado 和 Vitis HLS：用 2023.2。免费的 Standard 许可证包含 XCZU7EV。2023.2 版没有 `vitis-run`。`Makefile` 使用 `vitis_hls -f`。
- 电脑不需要 Git。Windows 10 自带 `tar`、`curl` 和 PowerShell。`make win-setup` 把 Rust 和 `uv` 装在 `WIN_DIR/.cache` 里。它不改 `PATH`。
- 板子：把开关 SW6 设为 DIP 1 = ON，DIP 2、3、4 = OFF（SD 卡启动）。内核没有 exFAT 和 FUSE，所以把 SSD 格式化为 ext4。在 `/etc/fstab` 里用 `nofail` 把它挂载到 `ZCU_OUT`。用户 `xilinx`（PYNQ 默认用户名）需要免密码的 `sudo`。
- PYNQ 4.0.0 用 Vivado 2025.2 构建。它可以加载 Vivado 2023.2 的比特流。`zcu-run` 的寄存器检查会测试这一点。

### 2.2 SSH

1. 在 Mac 的 `~/.ssh/config` 里，为电脑和板子各设一个别名：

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

2. 把 Mac 的公钥复制到电脑和板子（教程第 1.3 和 4.3 节）。由人自己输入密码。不要把密码写进命令、文件或日志。如果机器的地址变了，改它的 `HostName`。
3. 检查连接。每个命令都必须不问密码就能运行：

   ```sh
   ssh win "echo ok"
   ssh win "nvidia-smi"
   ssh win "echo %CUDA_PATH_V12_5%"
   ssh zcu "sudo -n true && echo ok"
   ssh zcu "mountpoint /mnt/out"
   ```

   结果依次是：`ok`、GPU 表格、CUDA 12.5 文件夹、`ok`、`/mnt/out is a mountpoint`。

## 3. 配置

```sh
cp local.mk.example local.mk
make help
```

编辑 `local.mk`。不要在有值的行上写注释：`make` 会保留值前面的空格。`make help` 列出 14 个目标。你也可以在命令行里设变量：`make win-vivado N=2 MHZ=250`。

| 变量 | 意思 | 默认值 |
|---|---|---|
| `WIN` | 电脑的 SSH 别名 | `win` |
| `WIN_DIR` | 电脑上的工作文件夹。用正斜杠。路径要短：超过 260 个字符时 Vivado 会失败。 | `local.mk.example` |
| `XILINX` | 电脑上含有 `Vivado/<XVER>` 和 `Vitis_HLS/<XVER>` 的文件夹。用正斜杠。 | `local.mk.example` |
| `XVER` | Vivado 和 Vitis HLS 的版本 | `2023.2` |
| `VCVARS` | Visual Studio 2017 Build Tools 的 `vcvars64.bat` 的路径 | `Makefile` |
| `ZCU` | 板子的 SSH 别名 | `zcu` |
| `ZCU_DIR` | 板子上的工作文件夹 | `/home/xilinx/sv` |
| `ZCU_OUT` | 板子上的输出文件夹（SSD，ext4） | `/mnt/out` |
| `START` | 所有任务的开始时间，UTC。用下载星表后第二天的 00:00 UTC。 | `2026-12-07T00:00:00` |
| `N` | 比特流里的通道数。最多 3。 | `2` |
| `MHZ` | PL 时钟，单位 MHz | `250` |
| `RUNS` | 每个计时运行的重复次数 | `3` |

## 4. 运行测试

### 4.1 步骤

标有（估计）的时间是估计值。其他时间是在 14 核 CPU 的 Mac 上测得的。

| # | 命令 | 机器 | 做什么 | 时间 |
|---|---|---|---|---|
| 1 | `make setup` | Mac | 安装 `uv` 和 Rust（如果没有）以及 Python 包。构建 `svcpu`。 | 5 分钟（估计） |
| 2 | `make data` | Mac | 下载当前的 CelesTrak 星表和地面站。生成 `data/masks.json`（空：所有站都是 5 度）和 `runs/masks_test.json`。 | 1 分钟（估计） |
| 3 | `make jobs` | Mac | 生成 5 个任务的输入。在每个任务上运行 P2。生成 small 和 full100 的标准答案 `ref.npy`。 | 20 分钟（估计）：full100 标准答案 10 分钟，full 上的 P2 4 分钟 |
| 4 | `make test` | Mac | 运行 `pytest`。它也在 Mac CPU 上运行 CUDA 和 PYNQ 的代码（只测逻辑）。 | 1 分钟 |
| 5 | `make bench-mac` | Mac | 给 d1 和 full 上的 P2 和 P3 计时。给 full100 上的 P1 计时。 | 25 分钟（估计） |
| 6 | `make win-setup` | 电脑 | 发送代码和任务输入。安装 Rust 和 `uv`。构建 `svcpu.exe`。 | 10 分钟（估计） |
| 7 | `make win-cuda` | 电脑 | 构建 `svcuda.exe`。运行 small。给 d1、full100 和 full 计时，输出到文件和到 `NUL`（不写盘）。记录 GPU 功率。 | 10 分钟（估计） |
| 8 | `make win-cpu` | 电脑 | 给 d1 和 full 上的 P2 计时。给 full100 上的 P1 计时。 | 1 小时（估计） |
| 9 | `make win-hls` | 电脑 | Vitis HLS：C 仿真、综合、协同仿真、导出 IP。 | 1 小时或更长（估计） |
| 10 | `make win-vivado N=2 MHZ=250` | 电脑 | Vivado：N 个通道的块设计，然后生成比特流。 | 1 到 3 小时（估计） |
| 11 | `make zcu-copy` | 板子 | 复制比特流、主机程序和任务输入。 | 2 分钟（估计） |
| 12 | `make zcu-run` | 板子 | 检查寄存器。运行 small。给 d1 和 full 计时。记录板子功率。 | 20 分钟（估计） |
| 13 | `make cmp` | Mac | 把每个输出和它的参照比较。 | 10 分钟（估计） |

### 4.2 命令

按这个顺序运行这些命令。最后一个命令在后台启动很长的 HLS 任务（`caffeinate -i` 让 Mac 保持唤醒）：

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

`make data` 下载今天的星表。星表每天都变，所以你的卫星数和过境数和 `README.md` 不同。只下载一次星表：如果文件不到 2 小时，`fetch` 会停止。

- 每次代码改变后，再运行一次 `make win-sync`。`win-setup` 会运行它。
- 等一分钟。然后读日志（`tail -3 runs/hls.log`）。当最后一行是 `exit 0` 时，运行完成。如果数字不是 0，读日志。
- 如果日志停了，而且没有 `exit` 行，说明 Mac 休眠了或网络中断了。再运行一次这一步。
- 选 N（第 4.3 节）。然后生成比特流。等 `runs/vivado.log` 里出现 `exit 0`：

  ```sh
  nohup caffeinate -i make win-vivado N=2 MHZ=250 > /dev/null 2>&1 &
  ```

- 如果日志里有 `timing is not met`，用 `MHZ=200` 再运行一次这一步。

在板子上和 Mac 上：

```sh
make zcu-copy
make zcu-run
make cmp
```

### 4.3 选 N

在 `runs/sv_hls_csynth.rpt` 里读一个通道的用量。对每种资源计算：通道数 = floor(0.85 x 总量 / 一个通道的用量)。N 是 4 个结果中最小的，但不要超过 3。

XCZU7EV 的总量：DSP 1,728。LUT 230,400。BRAM 312。URAM 96。

### 4.4 顺序和并行运行

| 规则 | 原因 |
|---|---|
| 先运行 `win-setup`。`win-hls` 在 `win-vivado` 之前。`win-vivado` 在 `zcu-copy` 之前。`zcu-copy` 在 `zcu-run` 之前。 | 每一步都用前一步的文件。 |
| 在 Mac 上单独运行 `bench-mac`。不要同时运行 `jobs`、`test` 或 `cmp`。 | 计时会不准。 |
| 不要同时运行 `win-cuda`、`win-cpu`、`win-hls`、`win-vivado` 中的任意两个。 | 电脑的 CPU 和 GPU 负载会改变计时。 |
| 不要同时运行两次 `zcu-run`。 | 只有一块板子。 |

Mac、电脑和板子是不同的机器。你可以在每台机器上同时运行一个目标。例如，在电脑上运行 `win-vivado`，同时在 Mac 上运行 `bench-mac`。`win-` 和 `zcu-` 目标只用很少的 Mac CPU 来做 `ssh` 和 `scp`。

## 5. 结果在哪里

所有文件都在 `runs/` 里。

| 文件 | 内容 | 怎么读 |
|---|---|---|
| `bench_mac.txt` | Mac 的时间：`mac P2 d1 real 14.80` | 每次运行一行。`README.md` 的表用第 2 次和第 3 次。 |
| `bench_win_cuda.txt` | P4 的时间：`win P4 d1 file 1.19` | `file` 是端到端时间。`NUL` 是计算时间（不写盘）。 |
| `bench_win_cpu.txt` | 电脑上 P2 和 P1 的时间 | 每次运行一行，单位是秒。 |
| `bench_zcu.txt` | 板子的时间：含 `lanes` 和 `real` 的行 | 输出到 `/dev/null` 的那次运行的 `real` 行是计算时间。 |
| `gpu_power.csv` | 时间、GPU 功率（W）、GPU 负载（%），每 200 ms 一行 | 用负载大于 0 的行计算平均功率。 |
| `zcu_power.txt` | 时间（epoch 秒）和板子 12 V 输入的功率，单位微瓦，每 0.5 s 一行 | 除以 10^6 得到瓦。用运行时间段内的行。 |
| `hls.log`、`vivado.log` | `win-hls` 和 `win-vivado` 的日志 | 最后一行必须是 `exit 0`。 |
| `sv_hls_csynth.rpt` | HLS 综合报告 | 循环 `pos`：II = 2。循环 `scan`、`bits`、`store`：II = 1。时钟估计：4.0 ns 或更小。`tin` 和 `tmb`：16 个 URAM。一个通道：DSP、LUT、BRAM 和 URAM 都不超过 40 %。 |
| `timing.rpt`、`utilization.rpt` | 比特流的时序和资源 | WNS 必须大于或等于 0。`timing.rpt` 显示真实时钟。 |

`runs/` 和 `data/` 不在 Git 里（`.gitignore`）。不要提交或公开它们。过境列表来自星表数据。星表数据的规则在计划的第 10.1 节。

## 6. 如果某一步失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `ssh` 要密码，或板子上的 `sudo` 要密码 | 没有设置密钥或 `sudo` 规则 | 做教程第 1.3 节（电脑）或第 4.3 节（板子）。 |
| `ssh` 卡住或被拒绝 | 地址变了，或 SSH 服务器没开 | 检查 `~/.ssh/config` 里的 `HostName`。启动 SSH 服务器。 |
| `build.bat` 找不到 `vcvars64.bat` | Visual Studio 在别的文件夹 | 修改 `cuda/build.bat` 和 `VCVARS` 里的路径。 |
| 找不到 `nvcc`，或不支持 `compute_86` | 没有设置 `CUDA_PATH_V12_5`，或用了旧的 CUDA | 做第 2.2 节的检查命令。 |
| `bd.tcl` 在 `board_part` 处停止 | 没有安装 ZCU104 板文件 | 用 Vivado 安装它们。 |
| `zcu-run` 很慢，或不能写入 `ZCU_OUT` | SSD 没有挂载 | 在板子上运行 `mountpoint /mnt/out`。检查 `/etc/fstab`。 |
| 寄存器列表的名字不同 | HLS 的名字变了 | 做教程第 4.5 节。 |
| `cmp` 打印 `'ok': False` | 有 bug，或文件来自不同的运行 | 不要改限值。删除 `runs/`。用同样的 `START` 和星表重新生成文件。 |
| `cmp` 内存不足 | full 的输出每个过境、每个文件约需 40 B | 关闭其他程序。用内存更大的 Mac。 |

更多失败表：教程第 2.4、3.4 和 4.2 节。
