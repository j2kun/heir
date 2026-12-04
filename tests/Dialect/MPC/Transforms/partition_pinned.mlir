// RUN: heir-opt --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-implement-kernels %s | FileCheck %s
// RUN: heir-opt --mpc-partition="round-latency=20000.0 bandwidth-weight=0.01" --mpc-implement-kernels %s | FileCheck %s --check-prefix=WAN

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>
!wire = !garbled_circuit.wires<i1>

mpc.kernel @mul_shared(%lhs: !additive, %rhs: !additive) -> !additive {
  %0 = secret_sharing.mul %lhs, %rhs : !additive
  mpc.yield %0 : !additive
}

mpc.kernel @mul_garbled(%lhs: !wires, %rhs: !wires) -> !wires {
  %0 = garbled_circuit.mul %lhs, %rhs : !wires
  mpc.yield %0 : !wires
}

mpc.kernel @div_garbled(%lhs: !wires, %rhs: !wires) -> !wires for "arith.divui" {
  %c = garbled_circuit.cmp ult, %lhs, %rhs : !wires
  %m = garbled_circuit.select %c, %lhs, %rhs : !wires
  mpc.yield %m : !wires
}

mpc.kernel @div_from_ss(%lhs: !additive, %rhs: !additive) -> !wires for "arith.divui" {
  %lw = mpc.convert %lhs : !additive to !wires
  %rw = mpc.convert %rhs : !additive to !wires
  %c = garbled_circuit.cmp ult, %lw, %rw : !wires
  %m = garbled_circuit.select %c, %lw, %rw : !wires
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
// ANNOT: func.func @pinned_mul_pulls_add(%[[a:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}, %[[b:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}, %[[c:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}) -> (i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">})
// ANNOT-NEXT: %[[p:.*]] = arith.muli %[[a]], %[[b]] {mpc.kernel = #mpc.kernel<@mul_garbled>} : i32
// ANNOT-NEXT: %[[s:.*]] = arith.addi %[[p]], %[[c]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: return %[[s]] : i32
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

// An op with explicit competing `mpc.kernel_candidates` selects `@mul_shared`
// under LAN and `@mul_garbled` under high-latency WAN.
// ANNOT: func.func @competing_kernel_candidates(
// ANNOT-NEXT: %[[p:.*]] = arith.muli %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
// ANNOT-NEXT: return %[[p]] : i32
// CHECK: func.func @competing_kernel_candidates(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !additive_i32
// CHECK-NEXT: %[[p:.*]] = secret_sharing.mul %[[a]], %[[b]] : !additive_i32
// CHECK-NEXT: return %[[p]] : !additive_i32
// WAN: func.func @competing_kernel_candidates(%[[a:.*]]: !wires_i32, %[[b:.*]]: !wires_i32) -> !wires_i32
// WAN-NEXT: %[[p:.*]] = garbled_circuit.mul %[[a]], %[[b]] : !wires_i32
// WAN-NEXT: return %[[p]] : !wires_i32
func.func @competing_kernel_candidates(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  %p = arith.muli %a, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[@mul_shared, @mul_garbled]>} : i32
  return %p : i32
}

// An op not natively supported by the built-in table (arith.divui) discovers
// competing module-level `mpc.kernel ... for "arith.divui"` kernels. With
// fan-out on `%p`, the solver picks `@div_garbled` so both calls share one
// conversion.
// ANNOT: func.func @discovered_target_op_kernels(
// ANNOT: %[[p:.*]] = arith.muli %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[pw:.*]] = mpc.convert_scheme %[[p]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT-NEXT: %[[m0:.*]] = arith.divui %[[pw]], %{{.*}} {mpc.kernel = #mpc.kernel<@div_garbled>} : i32
// ANNOT-NEXT: %[[m1:.*]] = arith.divui %[[pw]], %{{.*}} {mpc.kernel = #mpc.kernel<@div_garbled>} : i32
// CHECK: func.func @discovered_target_op_kernels(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32, %[[c:.*]]: !wires_i32, %[[d:.*]]: !wires_i32) -> (!wires_i32, !wires_i32)
// CHECK-NEXT: %[[p:.*]] = secret_sharing.mul %[[a]], %[[b]] : !additive_i32
// CHECK-NEXT: %[[pw:.*]] = mpc.convert %[[p]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[c0:.*]] = garbled_circuit.cmp ult, %[[pw]], %[[c]] : !wires_i32
// CHECK-NEXT: %[[m0:.*]] = garbled_circuit.select %[[c0]], %[[pw]], %[[c]] : !wires_i32
// CHECK-NEXT: %[[c1:.*]] = garbled_circuit.cmp ult, %[[pw]], %[[d]] : !wires_i32
// CHECK-NEXT: %[[m1:.*]] = garbled_circuit.select %[[c1]], %[[pw]], %[[d]] : !wires_i32
// CHECK-NEXT: return %[[m0]], %[[m1]] : !wires_i32, !wires_i32
func.func @discovered_target_op_kernels(
    %a: i32 {secret.secret}, %b: i32 {secret.secret},
    %c: i32 {secret.secret}, %d: i32 {secret.secret}) -> (i32, i32) {
  %p = arith.muli %a, %b : i32
  %m0 = arith.divui %p, %c : i32
  %m1 = arith.divui %p, %d : i32
  return %m0, %m1 : i32, i32
}

// An op not natively supported by the pass (arith.divui) pinned explicitly to a
// user-provided mpc.kernel.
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
  %m = arith.divui %p0, %p1 {mpc.kernel = #mpc.kernel<@div_garbled>} : i32
  return %m : i32
}

// A direct `mpc.scheme` pin on an op overrides the solver without defining a
// boilerplate `mpc.kernel`.
// CHECK: func.func @pinned_scheme_attr(%[[a:.*]]: !wires_i32, %[[b:.*]]: !wires_i32) -> !wires_i32
// CHECK-NEXT: %[[p:.*]] = garbled_circuit.mul %[[a]], %[[b]] : !wires_i32
// CHECK-NEXT: return %[[p]] : !wires_i32
func.func @pinned_scheme_attr(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  %p = arith.muli %a, %b {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
  return %p : i32
}

// A pinned op on an already-MPC-typed op is preserved by `--mpc-partition` and
// inlined cleanly by `--mpc-implement-kernels`.
// ANNOT: func.func @pinned_scheme_op(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !additive_i32
// ANNOT-NEXT: %[[p:.*]] = secret_sharing.mul %[[a]], %[[b]] {mpc.kernel = #mpc.kernel<@mul_by_way_of_garbling>} : !additive_i32
// ANNOT-NEXT: return %[[p]] : !additive_i32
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
