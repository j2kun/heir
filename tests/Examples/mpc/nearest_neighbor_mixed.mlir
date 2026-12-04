// RUN: heir-opt %s | FileCheck %s
// RUN: heir-opt --mpc-partition %s | FileCheck %s
// RUN: heir-opt --mpc-implement-kernels %s | FileCheck %s
// RUN: heir-opt --mpc-partition --mpc-implement-kernels %s | FileCheck %s

// The program of nearest_neighbor.mlir after `--mpc-partition` applies its
// kernels and selects schemes for the remaining ops. Running `--mpc-partition`
// on this already-partitioned form leaves it unchanged.
//
// - Each pinned op is replaced by the body of its kernel.
// - The ops that are not pinned, the subtractions and additions, are
//   implemented in additive secret sharing, where they are local. This is the
//   choice a partitioning pass would be expected to make here.
// - Each input is taken in the form in which its users take it: the
//   coordinates as additive shares, and the labels as garbled wires, because
//   their only user is the body of @select_garbled. There are no ops yet for
//   supplying inputs or revealing outputs.
//
// With these choices every value is already in the form in which its users
// take it. The only conversions are the two in the body of
// @less_than_garbled, where the program crosses from secret sharing to a
// garbled circuit.

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>

// CHECK: func.func @nearest_neighbor(
func.func @nearest_neighbor(
    %qx: !additive, %qy: !additive,
    %x0: !additive, %y0: !additive, %label0: !wires,
    %x1: !additive, %y1: !additive, %label1: !wires) -> !wires {
  // The squared distance from the query to (x0, y0). Each multiplication is
  // the body of @mul_shared.
  %dx0 = secret_sharing.sub %qx, %x0 : !additive
  %dy0 = secret_sharing.sub %qy, %y0 : !additive
  %dx0_squared = secret_sharing.mul %dx0, %dx0 : !additive
  %dy0_squared = secret_sharing.mul %dy0, %dy0 : !additive
  %distance0 = secret_sharing.add %dx0_squared, %dy0_squared : !additive

  // The squared distance from the query to (x1, y1).
  %dx1 = secret_sharing.sub %qx, %x1 : !additive
  %dy1 = secret_sharing.sub %qy, %y1 : !additive
  %dx1_squared = secret_sharing.mul %dx1, %dx1 : !additive
  %dy1_squared = secret_sharing.mul %dy1, %dy1 : !additive
  %distance1 = secret_sharing.add %dx1_squared, %dy1_squared : !additive

  // The body of @less_than_garbled.
  %lhs_wires = mpc.convert %distance0 : !additive to !wires
  %rhs_wires = mpc.convert %distance1 : !additive to !wires
  %first_is_nearer = garbled_circuit.cmp ult, %lhs_wires, %rhs_wires : !wires

  // The body of @select_garbled.
  %label = garbled_circuit.select %first_is_nearer, %label0, %label1 : !wires
  return %label : !wires
}

// CHECK-COUNT-4: secret_sharing.mul %{{.*}}, %{{.*}} : !additive_i32
// CHECK-COUNT-2: mpc.convert %{{.*}} : !additive_i32 to !wires_i32
// CHECK: garbled_circuit.cmp ult, %{{.*}}, %{{.*}} : !wires_i32
// CHECK: garbled_circuit.select %{{.*}}, %{{.*}}, %{{.*}} : !wires_i32
