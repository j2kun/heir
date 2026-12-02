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
