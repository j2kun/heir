// RUN: heir-opt --mpc-partition %s | FileCheck %s
// RUN: heir-opt --mpc-partition="latency-weight=10.0 bandwidth-weight=0.01" %s | FileCheck %s --check-prefix=WAN

// Pure arithmetic polynomial f(a, b) = a * a * b + b chooses secret sharing
// under the default LAN model.
// CHECK: func.func @polynomial(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !additive_i32
// CHECK-NEXT: %[[sq:.*]] = secret_sharing.mul %[[a]], %[[a]] : !additive_i32
// CHECK-NEXT: %[[p:.*]] = secret_sharing.mul %[[sq]], %[[b]] : !additive_i32
// CHECK-NEXT: %[[r:.*]] = secret_sharing.add %[[p]], %[[b]] : !additive_i32
// CHECK-NEXT: return %[[r]] : !additive_i32
func.func @polynomial(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  %sq = arith.muli %a, %a : i32
  %p = arith.muli %sq, %b : i32
  %r = arith.addi %p, %b : i32
  return %r : i32
}

// A single addition feeding a comparison stays in garbled circuits to avoid
// paying an additive-to-garbled conversion.
// CHECK: func.func @add_then_cmp(%[[a:.*]]: !wires_i32, %[[b:.*]]: !wires_i32, %[[c:.*]]: !wires_i32) -> !wires_i1
// CHECK-NEXT: %[[sum:.*]] = garbled_circuit.add %[[a]], %[[b]] : !wires_i32
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[sum]], %[[c]] : !wires_i32
// CHECK-NEXT: return %[[lt]] : !wires_i1
func.func @add_then_cmp(%a: i32 {secret.secret}, %b: i32 {secret.secret}, %c: i32 {secret.secret}) -> i1 {
  %sum = arith.addi %a, %b : i32
  %lt = arith.cmpi ult, %sum, %c : i32
  return %lt : i1
}

// A product feeding two comparisons stays in secret sharing and is converted
// once (shared across both comparisons).
// CHECK: func.func @shared_conversion(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32, %[[c:.*]]: !wires_i32, %[[d:.*]]: !wires_i32) -> (!wires_i1, !wires_i1)
// CHECK-NEXT: %[[prod:.*]] = secret_sharing.mul %[[a]], %[[b]] : !additive_i32
// CHECK-NEXT: %[[prod_w:.*]] = mpc.convert %[[prod]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[lt0:.*]] = garbled_circuit.cmp ult, %[[prod_w]], %[[c]] : !wires_i32
// CHECK-NEXT: %[[lt1:.*]] = garbled_circuit.cmp ult, %[[prod_w]], %[[d]] : !wires_i32
// CHECK-NEXT: return %[[lt0]], %[[lt1]] : !wires_i1, !wires_i1
func.func @shared_conversion(
    %a: i32 {secret.secret}, %b: i32 {secret.secret},
    %c: i32 {secret.secret}, %d: i32 {secret.secret}) -> (i1, i1) {
  %prod = arith.muli %a, %b : i32
  %lt0 = arith.cmpi ult, %prod, %c : i32
  %lt1 = arith.cmpi ult, %prod, %d : i32
  return %lt0, %lt1 : i1, i1
}

// Unpinned nearest-neighbor selects secret sharing for distance arithmetic,
// garbled circuits for comparison and selection, and inserts two conversions
// on the distances while taking labels directly as garbled wires.
// CHECK: func.func @nearest_neighbor_unpinned(%[[qx:.*]]: !additive_i32, %[[qy:.*]]: !additive_i32, %[[x0:.*]]: !additive_i32, %[[y0:.*]]: !additive_i32, %[[l0:.*]]: !wires_i32, %[[x1:.*]]: !additive_i32, %[[y1:.*]]: !additive_i32, %[[l1:.*]]: !wires_i32) -> !wires_i32
// CHECK: secret_sharing.sub
// CHECK: secret_sharing.mul
// CHECK: secret_sharing.add
// CHECK: mpc.convert %{{.*}} : !additive_i32 to !wires_i32
// CHECK: mpc.convert %{{.*}} : !additive_i32 to !wires_i32
// CHECK: garbled_circuit.cmp ult
// CHECK: garbled_circuit.select %{{.*}}, %[[l0]], %[[l1]] : !wires_i32
func.func @nearest_neighbor_unpinned(
    %qx: i32 {secret.secret}, %qy: i32 {secret.secret},
    %x0: i32 {secret.secret}, %y0: i32 {secret.secret}, %label0: i32 {secret.secret},
    %x1: i32 {secret.secret}, %y1: i32 {secret.secret}, %label1: i32 {secret.secret}) -> i32 {
  %dx0 = arith.subi %qx, %x0 : i32
  %dy0 = arith.subi %qy, %y0 : i32
  %dx0_sq = arith.muli %dx0, %dx0 : i32
  %dy0_sq = arith.muli %dy0, %dy0 : i32
  %d0 = arith.addi %dx0_sq, %dy0_sq : i32

  %dx1 = arith.subi %qx, %x1 : i32
  %dy1 = arith.subi %qy, %y1 : i32
  %dx1_sq = arith.muli %dx1, %dx1 : i32
  %dy1_sq = arith.muli %dy1, %dy1 : i32
  %d1 = arith.addi %dx1_sq, %dy1_sq : i32

  %lt = arith.cmpi ult, %d0, %d1 : i32
  %label = arith.select %lt, %label0, %label1 : i32
  return %label : i32
}

// `secret.generic` regions are partitioned and unwrapped into scheme ops.
// CHECK: func.func @secret_generic(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !wires_i1
// CHECK-NOT: secret.generic
// CHECK: %[[a_w:.*]] = mpc.convert %[[a]] : !additive_i32 to !wires_i32
// CHECK: %[[p:.*]] = secret_sharing.mul %[[a]], %[[b]] : !additive_i32
// CHECK: %[[p_w:.*]] = mpc.convert %[[p]] : !additive_i32 to !wires_i32
// CHECK: %[[c:.*]] = garbled_circuit.cmp ult, %[[p_w]], %[[a_w]] : !wires_i32
// CHECK: return %[[c]] : !wires_i1
func.func @secret_generic(%a: !secret.secret<i32>, %b: !secret.secret<i32>) -> !secret.secret<i1> {
  %0 = secret.generic(%a: !secret.secret<i32>, %b: !secret.secret<i32>) {
  ^body(%x: i32, %y: i32):
    %p = arith.muli %x, %y : i32
    %c = arith.cmpi ult, %p, %x : i32
    secret.yield %c : i1
  } -> !secret.secret<i1>
  return %0 : !secret.secret<i1>
}

// Pure plaintext functions are left untouched.
// CHECK: func.func @plaintext(%[[a:.*]]: i32, %[[b:.*]]: i32) -> i32
// CHECK-NEXT: %[[s:.*]] = arith.addi %[[a]], %[[b]] : i32
// CHECK-NEXT: return %[[s]] : i32
func.func @plaintext(%a: i32, %b: i32) -> i32 {
  %s = arith.addi %a, %b : i32
  return %s : i32
}

// Deep sequential multiplication chain: secret sharing under LAN, garbled
// circuits under high-latency WAN.
// CHECK: func.func @deep_chain(%[[x:.*]]: !additive_i32) -> !additive_i32
// CHECK-COUNT-6: secret_sharing.mul
// WAN: func.func @deep_chain(%[[x:.*]]: !wires_i32) -> !wires_i32
// WAN-COUNT-6: garbled_circuit.mul
func.func @deep_chain(%x: i32 {secret.secret}) -> i32 {
  %m1 = arith.muli %x, %x : i32
  %m2 = arith.muli %m1, %x : i32
  %m3 = arith.muli %m2, %x : i32
  %m4 = arith.muli %m3, %x : i32
  %m5 = arith.muli %m4, %x : i32
  %m6 = arith.muli %m5, %x : i32
  return %m6 : i32
}
