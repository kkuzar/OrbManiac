# Makefile - set up and run all tests from the Mac. Steps and order: docs/REPRODUCE_TESTS.md. List: make help
# Machine values (ssh hosts, folders) go in local.mk, which is not committed. Template: local.mk.example.
-include local.mk
WIN     ?= win
WIN_DIR ?= C:/OrbManiac
XILINX  ?= C:/Xilinx
XVER    ?= 2023.2
VCVARS  ?= C:\Program Files (x86)\Microsoft Visual Studio\2017\BuildTools\VC\Auxiliary\Build\vcvars64.bat
ZCU     ?= zcu
ZCU_DIR ?= /home/xilinx/sv
ZCU_OUT ?= /mnt/out
ZCU_SRC ?= /home/xilinx/OrbManiac
START   ?= 2026-12-07T00:00:00
N       ?= 2
MHZ     ?= 250
RUNS    ?= 3
CU      ?= svcuda svcuda_sync

export UV_CACHE_DIR := $(CURDIR)/.cache/uv
export CARGO_HOME   := $(CURDIR)/.cache/cargo
export RUSTUP_HOME  := $(CURDIR)/.cache/rustup
export PATH         := $(CARGO_HOME)/bin:$(HOME)/.local/bin:$(PATH)
SV   = cd py && uv run python -m sv
CPU  = rust/target/release/svcpu
TM   = /usr/bin/time -p
W    = $(subst /,\,$(WIN_DIR))
X    = $(subst /,\,$(XILINX))
WENV = call \"$(VCVARS)\" >nul && set \"RUSTUP_HOME=$(W)\.cache\rustup\" && set \"CARGO_HOME=$(W)\.cache\cargo\" && set \"UV_CACHE_DIR=$(W)\.cache\uv\" && set \"UV_PYTHON_INSTALL_DIR=$(W)\.cache\python\" && set \"PATH=$(W)\.cache\cargo\bin;$(W)\.cache\uv-bin;%PATH%\" &&
WT   = powershell -Command \"(Measure-Command { $(1) | Out-Host }).TotalSeconds\"
ZENV = cd $(ZCU_SRC) && export CARGO_HOME=$$PWD/.cache/cargo RUSTUP_HOME=$$PWD/.cache/rustup UV_CACHE_DIR=$$PWD/.cache/uv PATH=$$PWD/.cache/cargo/bin:$$HOME/.local/bin:$$PATH &&
ZPY  = ssh $(ZCU) "sudo bash -lc 'cd $(ZCU_DIR) && time python3 $(1)'" 2>&1
IN   = job.bin sat.bin grp.bin tab.bin meta.json
M_small   = --masks ../runs/masks_test.json
M_d1      = --masks ../data/masks.json
M_full    = $(M_d1)
M_full100 = $(M_d1)
A_small   = $(M_small) --days 1 --every 50
A_d1      = $(M_d1) --days 1
A_cosim   = --days 0.004 --every 500
A_full    = $(M_d1) --days 15
A_full100 = $(M_d1) --days 15 --every 100
.PHONY: help setup data jobs test bench-mac win-sync win-setup win-cuda win-cpu win-hls win-vivado zcu-jobs zcu-cpu-setup zcu-cpu zcu-copy zcu-run cmp

help:                ## list the targets
	@grep -E '^[a-z0-9-]+:.*##' Makefile | sed 's/:.*##/	/'

setup: $(CPU)        ## Mac: uv, Rust (in .cache), Python packages, svcpu
$(CPU):
	command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
	test -x $(CARGO_HOME)/bin/cargo || curl --proto '=https' -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal
	cd py && uv sync --extra metal --extra dev
	cd rust && cargo build --release

data: data/catalog.json data/masks.json runs/masks_test.json   ## Mac: catalog and ground stations (CelesTrak), masks
data/catalog.json:
	$(SV) fetch
data/masks.json:
	echo '{}' > $@
runs/masks_test.json:
	mkdir -p runs && cd py && uv run python -c "import json; json.dump({'KSAT:Svalbard': [5 + 10 * (a // 90 % 2) for a in range(360)], 'Aws:Ohio': 10}, open('../runs/masks_test.json', 'w'))"

jobs: $(foreach j,small d1 cosim full full100,runs/$(j)/pass.bin) runs/small/ref.npy runs/full100/ref.npy   ## Mac: inputs, P2 outputs, golden refs
runs/%/job.bin: | data $(CPU)
	$(SV) prep --cat ../data/catalog.json $(A_$*) --start $(START) --out ../runs/$*
runs/%/pass.bin: runs/%/job.bin
	$(CPU) runs/$* $@ $(if $(filter cosim,$*),200)
runs/%/ref.npy: runs/%/job.bin
	$(SV) ref --cat ../data/catalog.json $(M_$*) --out ../runs/$*

test: jobs           ## Mac: pytest (also runs the CUDA and PYNQ code on the CPU)
	cd py && SV_CAT=../data/catalog.json uv run pytest -q

bench-mac: jobs      ## Mac: P2 (Rust + C++) and P3 (Metal) on d1 and full, P1 (Python) on full100
	for j in d1 full; do for i in $$(seq $(RUNS)); do $(TM) $(CPU) runs/$$j runs/$$j/pass_p2b.bin 2>&1 | grep real | sed "s/^/mac P2 $$j /"; done; \
	  for i in $$(seq $(RUNS)); do (cd py && $(TM) uv run python -m sv metal ../runs/$$j) 2>&1 | grep real | sed "s/^/mac P3 $$j /"; done; done | tee runs/bench_mac.txt
	(cd py && $(TM) uv run python -m sv ref --cat ../data/catalog.json --masks ../data/masks.json --out ../runs/full100) 2>&1 | grep real | sed "s/^/mac P1 full100 /" | tee -a runs/bench_mac.txt

win-sync: jobs       ## PC: send the code (with changes not committed) and the job inputs
	-ssh $(WIN) "mkdir $(W)" 2>/dev/null
	T=$$(git stash create); git archive --format=tar $${T:-HEAD} | ssh $(WIN) "tar -xf - -C $(WIN_DIR)"
	for j in small d1 full full100; do ssh $(WIN) "mkdir $(W)\runs\\$$j" 2>/dev/null; scp -q $(addprefix runs/$$j/,$(IN)) $(WIN):$(WIN_DIR)/runs/$$j/; done

win-setup: win-sync  ## PC: Rust and uv in WIN_DIR/.cache (no PATH change), Python packages, svcpu, data
	-ssh $(WIN) "mkdir $(W)\.cache $(W)\data" 2>/dev/null
	ssh $(WIN) "curl -sSfL -o $(W)\.cache\rustup-init.exe https://win.rustup.rs/x86_64 && $(WENV) $(W)\.cache\rustup-init.exe -y --no-modify-path --profile minimal --default-host x86_64-pc-windows-msvc"
	ssh $(WIN) "powershell -ExecutionPolicy Bypass -Command \"\$$env:UV_INSTALL_DIR='$(W)\.cache\uv-bin'; \$$env:UV_NO_MODIFY_PATH='1'; irm https://astral.sh/uv/install.ps1 | iex\""
	scp -q -r data/catalog.json data/masks.json data/groundstations $(WIN):$(WIN_DIR)/data/
	scp -q runs/masks_test.json $(WIN):$(WIN_DIR)/runs/
	ssh $(WIN) "$(WENV) cd /d $(W)\py && uv sync && cd /d $(W)\rust && cargo build --release"

win-cuda:            ## PC: P4 CUDA build (svcuda, svcuda_sync); small; d1, full100, full timed to file and to NUL; GPU power
	ssh $(WIN) "$(W)\cuda\build.bat"
	for x in $(CU); do ssh $(WIN) "$(W)\cuda\\$$x.exe $(W)\runs\small $(W)\runs\small\pass_$${x#sv}.bin"; done
	ssh $(WIN) "nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu --format=csv,noheader,nounits -lms 200" > runs/gpu_power.csv & \
	for x in $(CU); do for j in d1 full100 full; do for o in file NUL; do for i in $$(seq $(RUNS)); do \
	  f=NUL; [ $$o = NUL ] || f="$(W)\runs\\$$j\pass_$${x#sv}.bin"; \
	  ssh $(WIN) "$(call WT,$(W)\cuda\\$$x.exe $(W)\runs\\$$j $$f)" | sed "s/^/win $$x $$j $$o /"; done; done; done; done | tee runs/bench_win_cuda.txt; \
	ssh $(WIN) "taskkill /im nvidia-smi.exe /f" >/dev/null
	for x in $(CU); do for j in small d1 full100 full; do scp -q $(WIN):$(WIN_DIR)/runs/$$j/pass_$${x#sv}.bin runs/$$j/; done; done

win-cpu:             ## PC: P2 (Rust + C++) on d1 and full, P1 (Python) on full100, on the PC CPU
	ssh $(WIN) "$(W)\rust\target\release\svcpu.exe $(W)\runs\small $(W)\runs\small\pass_cpu_win.bin"
	for j in d1 full; do for i in $$(seq $(RUNS)); do ssh $(WIN) "$(call WT,$(W)\rust\target\release\svcpu.exe $(W)\runs\\$$j $(W)\runs\\$$j\pass_cpu_win.bin)" | sed "s/^/win P2 $$j /"; done; done | tee runs/bench_win_cpu.txt
	ssh $(WIN) "$(WENV) cd /d $(W)\py && $(call WT,uv run python -m sv ref --cat ../data/catalog.json --masks ../data/masks.json --out ../runs/full100)" | sed "s/^/win P1 full100 /" | tee -a runs/bench_win_cpu.txt
	for j in small d1 full; do scp -q $(WIN):$(WIN_DIR)/runs/$$j/pass_cpu_win.bin runs/$$j/; done
	scp -q $(WIN):$(WIN_DIR)/runs/full100/ref.npy runs/full100/ref_win.npy

win-hls: jobs        ## PC: M7 Vitis HLS (csim, csynth, cosim, IP export). Log: runs/hls.log
	-ssh $(WIN) "if exist $(W)\fpga\hls\job rmdir /s /q $(W)\fpga\hls\job"
	scp -q -r runs/cosim $(WIN):$(WIN_DIR)/fpga/hls/job
	ssh -o ServerAliveInterval=60 $(WIN) "$(X)\Vitis_HLS\$(XVER)\settings64.bat && cd /d $(W)\fpga\hls && vitis_hls -f run_hls.tcl" > runs/hls.log 2>&1; echo "exit $$?" >> runs/hls.log
	scp -q $(WIN):$(WIN_DIR)/fpga/hls/job/pass_csim.bin $(WIN):$(WIN_DIR)/fpga/hls/job/pass_cosim.bin runs/cosim/
	scp -q $(WIN):$(WIN_DIR)/fpga/hls/sv_prj/sol/syn/report/sv_hls_csynth.rpt runs/

win-vivado:          ## PC: M8 bitstream with N lanes at MHZ. Log: runs/vivado.log
	ssh -o ServerAliveInterval=60 $(WIN) "$(X)\Vivado\$(XVER)\settings64.bat && cd /d $(W)\fpga\vivado && vivado -mode batch -nojournal -source bd.tcl -tclargs $(N) $(MHZ)" > runs/vivado.log 2>&1; echo "exit $$?" >> runs/vivado.log
	scp -q $(foreach f,sv.bit sv.hwh timing.rpt utilization.rpt,$(WIN):$(WIN_DIR)/fpga/vivado/$(f)) runs/

zcu-jobs: jobs       ## board: job inputs to ZCU_DIR
	ssh $(ZCU) "mkdir -p $(foreach j,small d1 full full100,$(ZCU_DIR)/$(j))"
	for j in small d1 full full100; do scp -q $(addprefix runs/$$j/,$(IN)) $(ZCU):$(ZCU_DIR)/$$j/; done

zcu-cpu-setup: zcu-jobs   ## board: code to ZCU_SRC, Rust and uv in ZCU_SRC/.cache, Python packages, svcpu, data
	ssh $(ZCU) "mkdir -p $(ZCU_SRC)/data $(ZCU_SRC)/runs/full100"
	T=$$(git stash create); git archive --format=tar $${T:-HEAD} | ssh $(ZCU) "tar -xf - -C $(ZCU_SRC)"
	scp -q -r data/catalog.json data/masks.json data/groundstations $(ZCU):$(ZCU_SRC)/data/
	scp -q runs/full100/meta.json $(ZCU):$(ZCU_SRC)/runs/full100/
	ssh $(ZCU) '$(ZENV) (test -x .cache/cargo/bin/cargo || curl --proto =https -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal) && (command -v uv || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh) && cd py && uv sync && cd ../rust && cargo build --release'

zcu-cpu:             ## board: P2 on small, d1 x RUNS, full x 1; P1 on full100; on the 4 Cortex-A53 cores
	ssh $(ZCU) '$(ZENV) rust/target/release/svcpu $(ZCU_DIR)/small $(ZCU_OUT)/pass_cpu_zcu_small.bin'
	{ for i in $$(seq $(RUNS)); do ssh $(ZCU) '$(ZENV) time rust/target/release/svcpu $(ZCU_DIR)/d1 $(ZCU_OUT)/pass_cpu_zcu_d1.bin' 2>&1; done; \
	  ssh $(ZCU) '$(ZENV) time rust/target/release/svcpu $(ZCU_DIR)/full $(ZCU_OUT)/pass_cpu_zcu_full.bin' 2>&1; \
	  ssh $(ZCU) '$(ZENV) cd py && time uv run python -m sv ref --cat ../data/catalog.json --masks ../data/masks.json --out ../runs/full100' 2>&1; } | grep -E "real|passes" | tee runs/bench_zcu_cpu.txt
	for j in small d1 full; do scp -q $(ZCU):$(ZCU_OUT)/pass_cpu_zcu_$$j.bin runs/$$j/pass_cpu_zcu.bin; done
	scp -q $(ZCU):$(ZCU_SRC)/runs/full100/ref.npy runs/full100/ref_zcu.npy

zcu-copy: zcu-jobs   ## board: bitstream and host program
	scp -q runs/sv.bit runs/sv.hwh fpga/pynq/svfpga.py $(ZCU):$(ZCU_DIR)/

zcu-run:             ## board: P5 register check; small; d1 x RUNS to /dev/null; d1, full100, full to ZCU_OUT; board power
	echo "from pynq import Overlay; print(Overlay('sv.bit').sv_hls_0.register_map)" | ssh $(ZCU) "sudo bash -lc 'cd $(ZCU_DIR) && python3 -'"
	ssh $(ZCU) 'h=$$(dirname $$(grep -l ina226 /sys/class/hwmon/*/name)); while :; do echo $$(date +%s.%N) $$(cat $$h/power1_input); sleep 0.5; done' > runs/zcu_power.txt & \
	{ $(call ZPY,svfpga.py small small/pass_fpga.bin); \
	  for i in $$(seq $(RUNS)); do $(call ZPY,svfpga.py d1 /dev/null); done; \
	  for j in d1 full100 full; do $(call ZPY,svfpga.py $$j $(ZCU_OUT)/pass_fpga_$$j.bin); done; \
	  $(call ZPY,svfpga.py full /dev/null); } | grep -E "lanes|real" | tee runs/bench_zcu.txt; \
	ssh $(ZCU) "pkill -f power1_input"
	scp -q $(ZCU):$(ZCU_DIR)/small/pass_fpga.bin runs/small/
	for j in d1 full100 full; do scp -q $(ZCU):$(ZCU_OUT)/pass_fpga_$$j.bin runs/$$j/pass_fpga.bin; done

cmp:                 ## Mac: compare every output with its golden (small, full100) or with P2 (d1, full, cosim)
	cd py && for f in ../runs/small/pass*.bin ../runs/full100/pass*.bin; do echo $$f; uv run python -m sv cmp $$f $${f%/*}/ref.npy; done
	cd py && for f in ../runs/d1/pass_*.bin ../runs/full/pass_*.bin ../runs/cosim/pass_csim.bin; do echo $$f; uv run python -m sv cmp $$f $${f%/*}/pass.bin; done
	cd py && test ! -f ../runs/cosim/pass_cosim.bin || uv run python -m sv cmp ../runs/cosim/pass_cosim.bin ../runs/cosim/pass_csim.bin
	cd py && for f in ../runs/full100/ref_*.npy; do uv run python -c "import numpy as n, sys; print(sys.argv[1], 'identical to the Mac P1:', n.array_equal(n.load('../runs/full100/ref.npy'), n.load(sys.argv[1])))" $$f; done
