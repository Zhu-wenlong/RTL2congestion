set clk_port ""
foreach c {clk clock CLK CLOCK clk_i clk_in} {
    if {[llength [get_ports -quiet $c]] > 0} {
        set clk_port $c
        break
    }
}
if {$clk_port ne ""} {
    create_clock -name core_clk -period 10.0 [get_ports $clk_port]
    set_input_delay 2.0 -clock core_clk [all_inputs -no_clocks]
    set_output_delay 2.0 -clock core_clk [all_outputs]
} else {
    create_clock -name virtual_clk -period 10.0
    set_input_delay 2.0 -clock virtual_clk [all_inputs]
    set_output_delay 2.0 -clock virtual_clk [all_outputs]
}
