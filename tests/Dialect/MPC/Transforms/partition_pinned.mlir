// RUN: heir-opt --mpc-partition %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>
!wire = !garbled_circuit.wires<i1>

mpc.kernel @mul_garbled(%lhs: !wires, %rhs: !wires) -> !wires {
  %0 = garbled_circuit.mul %lhs, %rhs : !wires
  mpc.yield %0 : !wires
}

mpc.kernel @min_garbled(%lhs: !wires, %rhs: !wires) -> !wires {
  %c = garbled_circuit.cmp ult, %lhs, %rhs : !wires
  %m = garbled_circuit.select %c, %lhs, %rhs : !wires
  mpc.yield %m : !wires
}

mpc.kernel @add_public(%shared: !additive, %public: i32) -> !additive {
  %0 = secret_sharing.add %shared, %shared : !additive
  mpc.yield %0 : !additive
}

mpc.kernel @mul_by_way_of_garbling(%lhs: !additive, %rhs: !additive) -> !additive {
  %0 = mpc.convert %lhs : !additive to !wires
  %1 = mpc.convert %rhs : !additive to !wires
  %2 = garbled_circuit.mul %0, %1 : !wires
  %3 = mpc.convert %2 : !wires to !additive
  mpc.yield %3 : !additive
}

// Pinning a multiplication to a garbled-circuit kernel overrides the solver's
// preference for secret sharing, and the unpinned downstream addition adapts
// to garbled circuits to avoid a conversion.
// CHECK: func.func @pinned_mul_pulls_add(%[[a:.*]]: !wires_i32, %[[b:.*]]: !wires_i32, %[[c:.*]]: !wires_i32) -> !wires_i32
// CHECK-NEXT: %[[p:.*]] = garbled_circuit.mul %[[a]], %[[b]] : !wires_i32
// CHECK-NEXT: %[[s:.*]] = garbled_circuit.add %[[p]], %[[c]] : !wires_i32
// CHECK-NEXT: return %[[s]] : !wires_i32
func.func @pinned_mul_pulls_add(
    %a: i32 {secret.secret}, %b: i32 {secret.secret}, %c: i32 {secret.secret}) -> i32 {
  %p = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@mul_garbled>} : i32
  %s = arith.addi %p, %c : i32
  return %s : i32
}

// An op not natively supported by the pass (arith.minui) can still be lowered
// when pinned to a user-provided mpc.kernel, with conversions inserted around
// it by the solver.
// CHECK: func.func @pinned_unsupported_op(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !wires_i32
// CHECK-NEXT: %[[p0:.*]] = secret_sharing.mul %[[a]], %[[a]] : !additive_i32
// CHECK-NEXT: %[[p0_w:.*]] = mpc.convert %[[p0]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[p1:.*]] = secret_sharing.mul %[[b]], %[[b]] : !additive_i32
// CHECK-NEXT: %[[p1_w:.*]] = mpc.convert %[[p1]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[p0_w]], %[[p1_w]] : !wires_i32
// CHECK-NEXT: %[[m:.*]] = garbled_circuit.select %[[lt]], %[[p0_w]], %[[p1_w]] : !wires_i32
// CHECK-NEXT: return %[[m]] : !wires_i32
func.func @pinned_unsupported_op(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  %p0 = arith.muli %a, %a : i32
  %p1 = arith.muli %b, %b : i32
  %m = arith.minui %p0, %p1 {mpc.kernel = #mpc.kernel<@min_garbled>} : i32
  return %m : i32
}

// A pinned op on an already-MPC-typed op is inlined cleanly.
// CHECK: func.func @pinned_scheme_op(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !additive_i32
// CHECK-NEXT: %[[aw:.*]] = mpc.convert %[[a]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[bw:.*]] = mpc.convert %[[b]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[pw:.*]] = garbled_circuit.mul %[[aw]], %[[bw]] : !wires_i32
// CHECK-NEXT: %[[ps:.*]] = mpc.convert %[[pw]] : !wires_i32 to !additive_i32
// CHECK-NEXT: return %[[ps]] : !additive_i32
func.func @pinned_scheme_op(%a: !additive, %b: !additive) -> !additive {
  %p = secret_sharing.mul %a, %b {mpc.kernel = #mpc.kernel<@mul_by_way_of_garbling>} : !additive
  return %p : !additive
}

// Pinned op inside secret.generic with a public operand produced by an
// untracked public op.
// CHECK: func.func @pinned_mixed_public(%[[s:.*]]: !additive_i32, %[[p:.*]]: i32) -> !additive_i32
// CHECK-NOT: secret.generic
// CHECK: %[[c:.*]] = arith.addi %[[p]], %[[p]] : i32
// CHECK: %[[r:.*]] = secret_sharing.add %[[s]], %[[s]] : !additive_i32
// CHECK: return %[[r]] : !additive_i32
func.func @pinned_mixed_public(%s: !secret.secret<i32>, %p: i32) -> !secret.secret<i32> {
  %0 = secret.generic(%s: !secret.secret<i32>, %p: i32) {
  ^body(%x: i32, %y: i32):
    %c = arith.addi %y, %y : i32
    %r = arith.addi %x, %c {mpc.kernel = #mpc.kernel<@add_public>} : i32
    secret.yield %r : i32
  } -> !secret.secret<i32>
  return %0 : !secret.secret<i32>
}
