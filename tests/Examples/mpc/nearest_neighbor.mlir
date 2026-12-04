// RUN: heir-opt %s | FileCheck %s
// RUN: heir-opt --wrap-generic %s | FileCheck %s --check-prefix=GENERIC
// RUN: heir-opt --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-implement-kernels %s | FileCheck %s --check-prefix=PARTITION
// RUN: heir-opt --wrap-generic --mpc-partition --mpc-implement-kernels %s | FileCheck %s --check-prefix=PARTITION

// An example of a user choosing the MPC scheme that implements individual ops.
//
// One party holds a query point (qx, qy). Another holds two labelled points,
// (x0, y0) with label0 and (x1, y1) with label1. The program returns the label
// of the point nearer to the query. It is a small relative of the minimum
// Euclidean distance benchmark of ABY (Demmler, Schneider and Zohner, NDSS
// 2015), which computes squared distances in arithmetic sharing and their
// minimum in a boolean circuit.
//
// The two schemes suit different ops of this program:
//
// - Multiplying two additively shared N-bit integers takes one round of
//   interaction and one precomputed multiplication triple. A garbled
//   multiplier has on the order of N^2 AND gates, between one and two thousand
//   for N = 32.
// - Additive shares cannot be compared directly. A garbled comparator has
//   about N AND gates, and so does a garbled selection.
//
// So the user pins each multiplication to a kernel that uses secret sharing,
// and pins the comparison and the selection to kernels that use a garbled
// circuit. The subtractions and additions are not pinned, which leaves the
// choice of their scheme to the compiler.
//
// Running `--mpc-partition` (directly or after `--wrap-generic`) solves the
// scheme-selection ILP for the unpinned ops, respects the pinned kernels, and
// annotates the cleartext IR; `--mpc-implement-kernels` then lowers the
// function to the mixed-protocol form shown in nearest_neighbor_mixed.mlir.

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>
!wire = !garbled_circuit.wires<i1>

// Multiplies in additive secret sharing. It takes its operands and returns
// its result as additive shares.
// CHECK: mpc.kernel @mul_shared(
mpc.kernel @mul_shared(%lhs: !additive, %rhs: !additive) -> !additive {
  %product = secret_sharing.mul %lhs, %rhs : !additive
  mpc.yield %product : !additive
}

// Compares in a garbled circuit. It takes its operands as additive shares and
// converts them itself, so its body uses two schemes. Its result is a garbled
// bit.
// CHECK: mpc.kernel @less_than_garbled(
mpc.kernel @less_than_garbled(%lhs: !additive, %rhs: !additive) -> !wire {
  %lhs_wires = mpc.convert %lhs : !additive to !wires
  %rhs_wires = mpc.convert %rhs : !additive to !wires
  %less = garbled_circuit.cmp ult, %lhs_wires, %rhs_wires : !wires
  mpc.yield %less : !wire
}

// Selects in a garbled circuit. It takes all of its operands as garbled wires
// and does no conversion itself. Whatever applies this kernel must supply the
// operands in that form.
// CHECK: mpc.kernel @select_garbled(
mpc.kernel @select_garbled(%condition: !wire, %true_value: !wires, %false_value: !wires) -> !wires {
  %selected = garbled_circuit.select %condition, %true_value, %false_value : !wires
  mpc.yield %selected : !wires
}

// The program is written on cleartext integers with its inputs marked secret.
// The `mpc.kernel` attribute on an op names the kernel that must implement it.
// CHECK: func.func @nearest_neighbor(
func.func @nearest_neighbor(
    %qx: i32 {secret.secret}, %qy: i32 {secret.secret},
    %x0: i32 {secret.secret}, %y0: i32 {secret.secret}, %label0: i32 {secret.secret},
    %x1: i32 {secret.secret}, %y1: i32 {secret.secret}, %label1: i32 {secret.secret}) -> i32 {
  // The squared distance from the query to (x0, y0).
  %dx0 = arith.subi %qx, %x0 : i32
  %dy0 = arith.subi %qy, %y0 : i32
  %dx0_squared = arith.muli %dx0, %dx0 {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  %dy0_squared = arith.muli %dy0, %dy0 {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  %distance0 = arith.addi %dx0_squared, %dy0_squared : i32

  // The squared distance from the query to (x1, y1).
  %dx1 = arith.subi %qx, %x1 : i32
  %dy1 = arith.subi %qy, %y1 : i32
  %dx1_squared = arith.muli %dx1, %dx1 {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  %dy1_squared = arith.muli %dy1, %dy1 {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  %distance1 = arith.addi %dx1_squared, %dy1_squared : i32

  // The label of the nearer point.
  %first_is_nearer = arith.cmpi ult, %distance0, %distance1 {mpc.kernel = #mpc.kernel<@less_than_garbled>} : i32
  %label = arith.select %first_is_nearer, %label0, %label1 {mpc.kernel = #mpc.kernel<@select_garbled>} : i32
  return %label : i32
}

// CHECK-COUNT-4: arith.muli %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
// CHECK: arith.cmpi ult, %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@less_than_garbled>} : i32
// CHECK: arith.select %{{.*}}, %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@select_garbled>} : i32

// The pins are kept when HEIR wraps the body of the program in a
// `secret.generic`.
// GENERIC: func.func @nearest_neighbor(
// GENERIC: secret.generic
// GENERIC-COUNT-4: arith.muli %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
// GENERIC: arith.cmpi ult, %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@less_than_garbled>} : i32
// GENERIC: arith.select %{{.*}}, %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@select_garbled>} : i32
// GENERIC: secret.yield

// Running `--mpc-partition` annotates the unpinned ops and boundary values
// while keeping the cleartext ops and kernel pins intact.
// ANNOT: func.func @nearest_neighbor(%[[qx:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[qy:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[x0:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[y0:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[l0:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}, %[[x1:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[y1:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[l1:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}) -> (i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">})
// ANNOT: arith.subi %[[qx]], %[[x0]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT: arith.muli %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
// ANNOT: arith.addi %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT: arith.cmpi ult, %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@less_than_garbled>} : i32
// ANNOT: arith.select %{{.*}}, %[[l0]], %[[l1]] {mpc.kernel = #mpc.kernel<@select_garbled>} : i32

// Running `--mpc-partition --mpc-implement-kernels` produces the mixed-protocol
// program: distance arithmetic in additive secret sharing, two conversions into
// garbled wires, and comparison/selection in garbled circuits.
// PARTITION: func.func @nearest_neighbor(%[[qx:.*]]: !additive_i32, %[[qy:.*]]: !additive_i32, %[[x0:.*]]: !additive_i32, %[[y0:.*]]: !additive_i32, %[[l0:.*]]: !wires_i32, %[[x1:.*]]: !additive_i32, %[[y1:.*]]: !additive_i32, %[[l1:.*]]: !wires_i32) -> !wires_i32
// PARTITION-NEXT: %[[dx0:.*]] = secret_sharing.sub %[[qx]], %[[x0]] : !additive_i32
// PARTITION-NEXT: %[[dy0:.*]] = secret_sharing.sub %[[qy]], %[[y0]] : !additive_i32
// PARTITION-NEXT: %[[dx0_sq:.*]] = secret_sharing.mul %[[dx0]], %[[dx0]] : !additive_i32
// PARTITION-NEXT: %[[dy0_sq:.*]] = secret_sharing.mul %[[dy0]], %[[dy0]] : !additive_i32
// PARTITION-NEXT: %[[d0:.*]] = secret_sharing.add %[[dx0_sq]], %[[dy0_sq]] : !additive_i32
// PARTITION-NEXT: %[[dx1:.*]] = secret_sharing.sub %[[qx]], %[[x1]] : !additive_i32
// PARTITION-NEXT: %[[dy1:.*]] = secret_sharing.sub %[[qy]], %[[y1]] : !additive_i32
// PARTITION-NEXT: %[[dx1_sq:.*]] = secret_sharing.mul %[[dx1]], %[[dx1]] : !additive_i32
// PARTITION-NEXT: %[[dy1_sq:.*]] = secret_sharing.mul %[[dy1]], %[[dy1]] : !additive_i32
// PARTITION-NEXT: %[[d1:.*]] = secret_sharing.add %[[dx1_sq]], %[[dy1_sq]] : !additive_i32
// PARTITION-NEXT: %[[d0_w:.*]] = mpc.convert %[[d0]] : !additive_i32 to !wires_i32
// PARTITION-NEXT: %[[d1_w:.*]] = mpc.convert %[[d1]] : !additive_i32 to !wires_i32
// PARTITION-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[d0_w]], %[[d1_w]] : !wires_i32
// PARTITION-NEXT: %[[res:.*]] = garbled_circuit.select %[[lt]], %[[l0]], %[[l1]] : !wires_i32
// PARTITION-NEXT: return %[[res]] : !wires_i32
