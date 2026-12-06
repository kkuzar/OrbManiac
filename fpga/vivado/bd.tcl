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
