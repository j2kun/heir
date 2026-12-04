// RUN: heir-opt --mpc-implement-kernels %s | FileCheck %s
// RUN: heir-opt --mpc-implement-kernels --mpc-implement-kernels %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>
!wire = !garbled_circuit.wires<i1>

mpc.kernel @min_garbled(%lhs: !wires, %rhs: !wires) -> !wires {
  %c = garbled_circuit.cmp ult, %lhs, %rhs : !wires
  %m = garbled_circuit.select %c, %lhs, %rhs : !wires
  mpc.yield %m : !wires
}

mpc.kernel @add_public(%shared: !additive, %public: i32) -> !additive {
  %0 = secret_sharing.add %shared, %shared : !additive
  mpc.yield %0 : !additive
}

// Standalone lowering of hand-annotated IR without running `--mpc-partition`:
// `mpc.scheme` annotations, `mpc.convert_scheme`, and `mpc.kernel` inlining.
// CHECK: func.func @hand_annotated(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32, %[[c:.*]]: !wires_i32) -> !wires_i32
// CHECK-NEXT: %[[p:.*]] = secret_sharing.mul %[[a]], %[[b]] : !additive_i32
// CHECK-NEXT: %[[pw:.*]] = mpc.convert %[[p]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[pw]], %[[c]] : !wires_i32
// CHECK-NEXT: %[[m:.*]] = garbled_circuit.select %[[lt]], %[[pw]], %[[c]] : !wires_i32
// CHECK-NEXT: return %[[m]] : !wires_i32
func.func @hand_annotated(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret},
    %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret},
    %c: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret})
    -> (i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">}) {
  %p = arith.muli %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  %pw = mpc.convert_scheme %p : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  %m = arith.minui %pw, %c {mpc.kernel = #mpc.kernel<@min_garbled>} : i32
  return %m : i32
}

// A same-scheme `mpc.convert_scheme` folds away cleanly during lowering, and
// an omitted result `mpc.scheme` is inferred from the returned value.
// CHECK: func.func @same_scheme_convert(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !additive_i32
// CHECK-NOT: mpc.convert
// CHECK-NEXT: %[[s:.*]] = secret_sharing.add %[[a]], %[[b]] : !additive_i32
// CHECK-NEXT: return %[[s]] : !additive_i32
func.func @same_scheme_convert(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> i32 {
  %a2 = mpc.convert_scheme %a : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"secret_sharing">
  %s = arith.addi %a2, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  return %s : i32
}

// `secret.generic` unwrapping with both secret and public operands and an
// outer `mpc.convert_scheme` on `!secret.secret<i32>`.
// CHECK: func.func @generic_with_outer_convert(%[[s:.*]]: !additive_i32, %[[p:.*]]: i32) -> !wires_i32
// CHECK-NOT: secret.generic
// CHECK: %[[sw:.*]] = mpc.convert %[[s]] : !additive_i32 to !wires_i32
// CHECK: %[[doubled:.*]] = arith.addi %[[p]], %[[p]] : i32
// CHECK: %[[s2:.*]] = secret_sharing.add %[[s]], %[[s]] : !additive_i32
// CHECK: %[[s2w:.*]] = mpc.convert %[[s2]] : !additive_i32 to !wires_i32
// CHECK: %[[sum:.*]] = garbled_circuit.add %[[s2w]], %[[sw]] : !wires_i32
// CHECK: return %[[sum]] : !wires_i32
func.func @generic_with_outer_convert(
    %s: !secret.secret<i32> {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %p: i32)
    -> (!secret.secret<i32> {mpc.scheme = #mpc.scheme<"garbled_circuit">}) {
  %sw = mpc.convert_scheme %s : !secret.secret<i32> from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  %0 = secret.generic(%s: !secret.secret<i32>, %sw: !secret.secret<i32>, %p: i32) {
  ^body(%x: i32, %xw: i32, %y: i32):
    %doubled = arith.addi %y, %y : i32
    %s2 = arith.addi %x, %doubled {mpc.kernel = #mpc.kernel<@add_public>} : i32
    %s2w = mpc.convert_scheme %s2 : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
    %sum = arith.addi %s2w, %xw {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
    secret.yield %sum : i32
  } -> !secret.secret<i32>
  return %0 : !secret.secret<i32>
}

// `scf.for`, `scf.if`, and `scf.while` infer their block-argument and result
// types from incoming forwarding operands without running the ILP solver.
// CHECK: func.func @region_branch_standalone(%[[cond:.*]]: i1, %[[x:.*]]: !additive_i32, %[[y:.*]]: !wires_i32, %[[lb:.*]]: index, %[[ub:.*]]: index, %[[step:.*]]: index) -> !wires_i32
// CHECK: %[[loop:.*]] = scf.for %{{.*}} = %[[lb]] to %[[ub]] step %[[step]] iter_args(%[[acc:.*]] = %[[x]]) -> (!additive_i32) {
// CHECK-NEXT: %[[m:.*]] = secret_sharing.mul %[[acc]], %[[acc]] : !additive_i32
// CHECK-NEXT: scf.yield %[[m]] : !additive_i32
// CHECK-NEXT: }
// CHECK: %[[branch:.*]] = scf.if %[[cond]] -> (!wires_i32) {
// CHECK-NEXT: %[[lw:.*]] = mpc.convert %[[loop]] : !additive_i32 to !wires_i32
// CHECK-NEXT: scf.yield %[[lw]] : !wires_i32
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[add:.*]] = garbled_circuit.add %[[y]], %[[y]] : !wires_i32
// CHECK-NEXT: scf.yield %[[add]] : !wires_i32
// CHECK-NEXT: }
// CHECK: %[[w:.*]] = scf.while (%[[warg:.*]] = %[[branch]]) : (!wires_i32) -> !wires_i32 {
// CHECK-NEXT: %[[sub:.*]] = garbled_circuit.sub %[[warg]], %[[y]] : !wires_i32
// CHECK-NEXT: scf.condition(%[[cond]]) %[[sub]] : !wires_i32
// CHECK-NEXT: } do {
// CHECK-NEXT: ^bb0(%[[after:.*]]: !wires_i32):
// CHECK-NEXT: scf.yield %[[after]] : !wires_i32
// CHECK-NEXT: }
// CHECK-NEXT: return %[[w]] : !wires_i32
func.func @region_branch_standalone(
    %cond: i1,
    %x: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret},
    %y: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret},
    %lb: index, %ub: index, %step: index)
    -> (i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">}) {
  %loop = scf.for %i = %lb to %ub step %step iter_args(%acc = %x) -> (i32) {
    %m = arith.muli %acc, %acc {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
    scf.yield %m : i32
  }
  %branch = scf.if %cond -> (i32) {
    %lw = mpc.convert_scheme %loop : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
    scf.yield %lw : i32
  } else {
    %add = arith.addi %y, %y {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
    scf.yield %add : i32
  }
  %w = scf.while (%warg = %branch) : (i32) -> (i32) {
    %sub = arith.subi %warg, %y {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
    scf.condition(%cond) %sub : i32
  } do {
  ^bb0(%after: i32):
    scf.yield %after : i32
  }
  return %w : i32
}

// Pure plaintext functions are untouched.
// CHECK: func.func @plaintext(%[[a:.*]]: i32, %[[b:.*]]: i32) -> i32
// CHECK-NEXT: %[[s:.*]] = arith.addi %[[a]], %[[b]] : i32
// CHECK-NEXT: return %[[s]] : i32
func.func @plaintext(%a: i32, %b: i32) -> i32 {
  %s = arith.addi %a, %b : i32
  return %s : i32
}

// Standalone lowering of `mpc.party` boundaries and `mpc.assign_scheme`.
// CHECK: func.func @party_and_assign_scheme(%[[a:.*]]: i32, %[[pub:.*]]: i32) -> i32
// CHECK-NEXT: %[[in:.*]] = mpc.input %[[a]] : i32 -> !additive_i32 from #mpc.party<"server">
// CHECK-NEXT: %[[p:.*]] = mpc.from_public %[[pub]] : i32 -> !additive_i32
// CHECK-NEXT: %[[m:.*]] = secret_sharing.mul %[[in]], %[[p]] : !additive_i32
// CHECK-NEXT: %[[out:.*]] = mpc.reveal %[[m]] : !additive_i32 -> i32 to #mpc.party<"client">
// CHECK-NEXT: return %[[out]] : i32
func.func @party_and_assign_scheme(
    %a: i32 {mpc.party = #mpc.party<"server">, mpc.scheme = #mpc.scheme<"secret_sharing">},
    %pub: i32) -> (i32 {mpc.party = #mpc.party<"client">, mpc.scheme = #mpc.scheme<"secret_sharing">}) {
  %p = mpc.assign_scheme %pub : i32 to #mpc.scheme<"secret_sharing">
  %m = arith.muli %a, %p {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  return %m : i32
}
