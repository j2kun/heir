// RUN: heir-opt %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>
!wire = !garbled_circuit.wires<i1>

// A kernel that computes in the scheme in which it receives its arguments.
// CHECK: mpc.kernel @mul_shared(%[[lhs:.*]]: !additive_i32, %[[rhs:.*]]: !additive_i32) -> !additive_i32 {
// CHECK-NEXT: %[[product:.*]] = secret_sharing.mul %[[lhs]], %[[rhs]] : !additive_i32
// CHECK-NEXT: mpc.yield %[[product]] : !additive_i32
// CHECK-NEXT: }
mpc.kernel @mul_shared(%lhs: !additive, %rhs: !additive) -> !additive {
  %product = secret_sharing.mul %lhs, %rhs : !additive
  mpc.yield %product : !additive
}

// A kernel that receives its arguments in one scheme and computes in another.
// CHECK: mpc.kernel @less_than_garbled(%[[lhs:.*]]: !additive_i32, %[[rhs:.*]]: !additive_i32) -> !wires_i1 {
// CHECK-NEXT: %[[lhs_wires:.*]] = mpc.convert %[[lhs]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[rhs_wires:.*]] = mpc.convert %[[rhs]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[less:.*]] = garbled_circuit.cmp ult, %[[lhs_wires]], %[[rhs_wires]] : !wires_i32
// CHECK-NEXT: mpc.yield %[[less]] : !wires_i1
// CHECK-NEXT: }
mpc.kernel @less_than_garbled(%lhs: !additive, %rhs: !additive) -> !wire {
  %lhs_wires = mpc.convert %lhs : !additive to !wires
  %rhs_wires = mpc.convert %rhs : !additive to !wires
  %less = garbled_circuit.cmp ult, %lhs_wires, %rhs_wires : !wires
  mpc.yield %less : !wire
}

// A kernel may have several results, arguments and results that are not in
// any MPC scheme, and attributes of its own.
// CHECK: mpc.kernel @swap(%[[shared:.*]]: !additive_i32, %[[public:.*]]: i32) -> (i32, !additive_i32) attributes {note = "kept"} {
// CHECK-NEXT: mpc.yield %[[public]], %[[shared]] : i32, !additive_i32
// CHECK-NEXT: }
mpc.kernel @swap(%shared: !additive, %public: i32) -> (i32, !additive) attributes {note = "kept"} {
  mpc.yield %public, %shared : i32, !additive
}

// A kernel may be private, and the terminator of a kernel with no results may
// be left out.
// CHECK: mpc.kernel private @empty() {
// CHECK-NEXT: mpc.yield
// CHECK-NEXT: }
mpc.kernel private @empty() {
}

// Ops are pinned to kernels with the `mpc.kernel` attribute. The kernel takes
// one argument per operand and returns one result per result, each as either
// the type on the op or an MPC type that represents it.
// CHECK: func.func @pinned(
func.func @pinned(%a: i32, %b: i32) -> i1 {
  // CHECK: arith.muli %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  %product = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  // CHECK: arith.cmpi ult, %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@less_than_garbled>} : i32
  %less = arith.cmpi ult, %product, %b {mpc.kernel = #mpc.kernel<@less_than_garbled>} : i32
  return %less : i1
}

// An op in the body of a `secret.generic` may be pinned.
// CHECK: func.func @pinned_in_generic
func.func @pinned_in_generic(%a: !secret.secret<i32>, %b: !secret.secret<i32>) -> !secret.secret<i32> {
  %0 = secret.generic(%a: !secret.secret<i32>, %b: !secret.secret<i32>) {
  ^body(%x: i32, %y: i32):
    // CHECK: arith.muli %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
    %product = arith.muli %x, %y {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
    secret.yield %product : i32
  } -> !secret.secret<i32>
  return %0 : !secret.secret<i32>
}

// An op whose operands and results are already in an MPC scheme may be pinned
// to a kernel that implements it by way of another scheme, and the kernel may
// be defined after the op that is pinned to it.
// CHECK: func.func @pinned_scheme_op
func.func @pinned_scheme_op(%a: !additive, %b: !additive) -> !additive {
  // CHECK: secret_sharing.mul %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@mul_by_way_of_garbling>} : !additive_i32
  %product = secret_sharing.mul %a, %b {mpc.kernel = #mpc.kernel<@mul_by_way_of_garbling>} : !additive
  return %product : !additive
}

// CHECK: mpc.kernel @mul_by_way_of_garbling
mpc.kernel @mul_by_way_of_garbling(%lhs: !additive, %rhs: !additive) -> !additive {
  %lhs_wires = mpc.convert %lhs : !additive to !wires
  %rhs_wires = mpc.convert %rhs : !additive to !wires
  %product = garbled_circuit.mul %lhs_wires, %rhs_wires : !wires
  %product_shared = mpc.convert %product : !wires to !additive
  mpc.yield %product_shared : !additive
}

// A kernel may declare the op name it implements via `for "..."`.
// CHECK: mpc.kernel @min_garbled(%[[lhs:.*]]: !wires_i32, %[[rhs:.*]]: !wires_i32) -> !wires_i32 for "arith.minui" {
mpc.kernel @min_garbled(%lhs: !wires, %rhs: !wires) -> !wires for "arith.minui" {
  %c = garbled_circuit.cmp ult, %lhs, %rhs : !wires
  %m = garbled_circuit.select %c, %lhs, %rhs : !wires
  mpc.yield %m : !wires
}

// Ops may carry competing kernel candidates or a direct scheme annotation, and
// function arguments and results may carry `mpc.scheme`.
// CHECK: func.func @candidates_and_scheme(%[[a:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}, %[[b:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> (i32 {mpc.scheme = #mpc.scheme<"secret_sharing">})
func.func @candidates_and_scheme(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">})
    -> (i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) {
  // CHECK: arith.muli %[[a]], %[[b]] {mpc.kernel_candidates = #mpc.kernel_candidates<[@mul_shared, @mul_by_way_of_garbling]>} : i32
  %p = arith.muli %a, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[@mul_shared, @mul_by_way_of_garbling]>} : i32
  // CHECK: arith.addi %{{.*}}, %[[b]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  %s = arith.addi %p, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  return %s : i32
}
