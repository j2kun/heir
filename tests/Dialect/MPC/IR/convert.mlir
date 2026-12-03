// RUN: heir-opt %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>

// CHECK: func.func @test_convert(%[[x:.*]]: !additive_i32, %[[y:.*]]: !wires_i32) -> (!wires_i32, !additive_i32)
func.func @test_convert(%x: !additive, %y: !wires) -> (!wires, !additive) {
  // CHECK: %[[x_wires:.*]] = mpc.convert %[[x]] : !additive_i32 to !wires_i32
  %x_wires = mpc.convert %x : !additive to !wires
  // CHECK: %[[y_shared:.*]] = mpc.convert %[[y]] : !wires_i32 to !additive_i32
  %y_shared = mpc.convert %y : !wires to !additive
  // CHECK: return %[[x_wires]], %[[y_shared]] : !wires_i32, !additive_i32
  return %x_wires, %y_shared : !wires, !additive
}

// CHECK: func.func @test_convert_scheme(%[[x:.*]]: i32, %[[s:.*]]: !secret.secret<i32>) -> (i32, !secret.secret<i32>)
func.func @test_convert_scheme(%x: i32, %s: !secret.secret<i32>) -> (i32, !secret.secret<i32>) {
  // CHECK: %[[x_gc:.*]] = mpc.convert_scheme %[[x]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  %x_gc = mpc.convert_scheme %x : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  // CHECK: %[[s_ss:.*]] = mpc.convert_scheme %[[s]] : !secret.secret<i32> from #mpc.scheme<"garbled_circuit"> to #mpc.scheme<"secret_sharing">
  %s_ss = mpc.convert_scheme %s : !secret.secret<i32> from #mpc.scheme<"garbled_circuit"> to #mpc.scheme<"secret_sharing">
  // CHECK: return %[[x_gc]], %[[s_ss]] : i32, !secret.secret<i32>
  return %x_gc, %s_ss : i32, !secret.secret<i32>
}
