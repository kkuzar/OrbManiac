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
