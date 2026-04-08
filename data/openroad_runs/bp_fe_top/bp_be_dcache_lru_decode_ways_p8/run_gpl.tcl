read_lef $::env(TECH_LEF)
read_lef $::env(SC_LEF)
read_liberty $::env(LIBERTY)
read_verilog $::env(SYNTH_NETLIST)
link_design $::env(MODULE_NAME)

source $::env(SDC_FILE)
source $::env(SET_RC_TCL)

initialize_floorplan -utilization $::env(FLOORPLAN_UTIL) \
    -aspect_ratio $::env(ASPECT_RATIO) \
    -core_space 2 \
    -site FreePDK45_38x28_10R_NP_162NW_34O

source $::env(TRACKS_TCL)

place_pins -hor_layers metal3 \
           -ver_layers metal4

insert_tiecells LOGIC1_X1/Z
insert_tiecells LOGIC0_X1/Z

global_placement -routability_driven \
    -density 0.70 \
    -pad_left 1 \
    -pad_right 1 \
    -routability_snapshot_overflow 0.6 \
    -routability_check_overflow 0.3 \
    -routability_max_density 0.99 \
    -routability_target_rc_metric 1.01 \
    -routability_inflation_ratio_coef 2.0 \
    -routability_max_inflation_ratio 3.0 \
    -routability_rc_coefficients {1.0 1.0 0.0 0.0}

estimate_parasitics -placement

set db [::ord::get_db]
set chip [$db getChip]
set block [$chip getBlock]
puts "NUM_CELLS: [llength [$block getInsts]]"
puts "NUM_NETS: [llength [$block getNets]]"

report_checks -path_delay max -digits 3
report_tns
report_wns
report_design_area

set_global_routing_layer_adjustment metal2-metal3 0.5
set_global_routing_layer_adjustment metal4-metal10 0.25
set_routing_layers -signal metal2-metal10

global_route -allow_congestion -verbose

exit
