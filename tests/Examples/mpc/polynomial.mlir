// RUN: heir-opt %s | FileCheck %s

// A small sample program, f(a, b) = a * a * b + b on 32-bit integers, written
// by hand in each of the two MPC scheme dialects.

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>

// On additively secret-shared integers. Each multiplication requires the
// parties to interact. The addition is local.
// CHECK: func.func @f_secret_sharing(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !additive_i32
func.func @f_secret_sharing(%a: !additive, %b: !additive) -> !additive {
  // CHECK-NEXT: %[[square:.*]] = secret_sharing.mul %[[a]], %[[a]] : !additive_i32
  %square = secret_sharing.mul %a, %a : !additive
  // CHECK-NEXT: %[[product:.*]] = secret_sharing.mul %[[square]], %[[b]] : !additive_i32
  %product = secret_sharing.mul %square, %b : !additive
  // CHECK-NEXT: %[[result:.*]] = secret_sharing.add %[[product]], %[[b]] : !additive_i32
  %result = secret_sharing.add %product, %b : !additive
  // CHECK-NEXT: return %[[result]] : !additive_i32
  return %result : !additive
}

// As a garbled circuit. Each op stands for a boolean circuit: two multipliers
// and an adder.
// CHECK: func.func @f_garbled_circuit(%[[a:.*]]: !wires_i32, %[[b:.*]]: !wires_i32) -> !wires_i32
func.func @f_garbled_circuit(%a: !wires, %b: !wires) -> !wires {
  // CHECK-NEXT: %[[square:.*]] = garbled_circuit.mul %[[a]], %[[a]] : !wires_i32
  %square = garbled_circuit.mul %a, %a : !wires
  // CHECK-NEXT: %[[product:.*]] = garbled_circuit.mul %[[square]], %[[b]] : !wires_i32
  %product = garbled_circuit.mul %square, %b : !wires
  // CHECK-NEXT: %[[result:.*]] = garbled_circuit.add %[[product]], %[[b]] : !wires_i32
  %result = garbled_circuit.add %product, %b : !wires
  // CHECK-NEXT: return %[[result]] : !wires_i32
  return %result : !wires
}
