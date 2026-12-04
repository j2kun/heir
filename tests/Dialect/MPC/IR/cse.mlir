// RUN: heir-opt --cse %s | FileCheck %s

// Conversions have no side effects, so a value that is converted to the same
// representation for several users is converted once.

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>

// CHECK: func.func @repeated_conversion(%[[x:.*]]: !additive_i32) -> !wires_i32
func.func @repeated_conversion(%x: !additive) -> !wires {
  // CHECK-NEXT: %[[x_wires:.*]] = mpc.convert %[[x]] : !additive_i32 to !wires_i32
  // CHECK-NEXT: %[[sum:.*]] = garbled_circuit.add %[[x_wires]], %[[x_wires]] : !wires_i32
  // CHECK-NEXT: return %[[sum]] : !wires_i32
  %0 = mpc.convert %x : !additive to !wires
  %1 = mpc.convert %x : !additive to !wires
  %sum = garbled_circuit.add %0, %1 : !wires
  return %sum : !wires
}
