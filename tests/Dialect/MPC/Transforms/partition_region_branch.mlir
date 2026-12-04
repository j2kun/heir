// RUN: heir-opt --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-implement-kernels %s | FileCheck %s

!wires = !garbled_circuit.wires<i32>

mpc.kernel @mul_garbled(%lhs: !wires, %rhs: !wires) -> !wires {
  %0 = garbled_circuit.mul %lhs, %rhs : !wires
  mpc.yield %0 : !wires
}

// A loop computing secret multiplications followed by a comparison outside
// keeps the entire loop in secret sharing and converts the result once after
// the loop.
// ANNOT: func.func @for_hoists_conversion_after_loop(%[[x:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[y:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}, %[[lb:.*]]: index, %[[ub:.*]]: index, %[[step:.*]]: index) -> (i1 {mpc.scheme = #mpc.scheme<"garbled_circuit">})
// ANNOT: %[[r:.*]] = scf.for %{{.*}} = %[[lb]] to %[[ub]] step %[[step]] iter_args(%[[acc:.*]] = %[[x]]) -> (i32) {
// ANNOT-NOT: mpc.convert_scheme
// ANNOT-NEXT: %[[sq:.*]] = arith.muli %[[acc]], %[[acc]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: scf.yield %[[sq]] : i32
// ANNOT-NEXT: }
// ANNOT-NEXT: %[[rw:.*]] = mpc.convert_scheme %[[r]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT-NEXT: %[[lt:.*]] = arith.cmpi ult, %[[rw]], %[[y]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: return %[[lt]] : i1
// CHECK: func.func @for_hoists_conversion_after_loop(%[[x:.*]]: !additive_i32, %[[y:.*]]: !wires_i32, %[[lb:.*]]: index, %[[ub:.*]]: index, %[[step:.*]]: index) -> !wires_i1
// CHECK: %[[r:.*]] = scf.for %{{.*}} = %[[lb]] to %[[ub]] step %[[step]] iter_args(%[[acc:.*]] = %[[x]]) -> (!additive_i32) {
// CHECK-NOT: mpc.convert
// CHECK-NEXT: %[[sq:.*]] = secret_sharing.mul %[[acc]], %[[acc]] : !additive_i32
// CHECK-NEXT: scf.yield %[[sq]] : !additive_i32
// CHECK-NEXT: }
// CHECK-NEXT: %[[rw:.*]] = mpc.convert %[[r]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[rw]], %[[y]] : !wires_i32
// CHECK-NEXT: return %[[lt]] : !wires_i1
func.func @for_hoists_conversion_after_loop(
    %x: i32 {secret.secret}, %y: i32 {secret.secret},
    %lb: index, %ub: index, %step: index) -> i1 {
  %r = scf.for %i = %lb to %ub step %step iter_args(%acc = %x) -> (i32) {
    %sq = arith.muli %acc, %acc : i32
    scf.yield %sq : i32
  }
  %lt = arith.cmpi ult, %r, %y : i32
  return %lt : i1
}

// A static-trip-count loop running comparisons/selections on a value produced
// by secret-sharing multiplication hoists the SS->GC conversion before the
// loop and reuses it for both iter_arg entry and loop-invariant uses inside
// the body.
// ANNOT: func.func @for_hoists_entry_conversion(
// ANNOT: %[[p:.*]] = arith.muli %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[pw:.*]] = mpc.convert_scheme %[[p]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT: %[[r:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[acc:.*]] = %[[pw]]) -> (i32) {
// ANNOT-NOT: mpc.convert_scheme
// ANNOT-NEXT: %[[lt:.*]] = arith.cmpi ult, %[[acc]], %[[pw]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: %[[sel:.*]] = arith.select %[[lt]], %[[acc]], %[[pw]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: scf.yield %[[sel]] : i32
// ANNOT-NEXT: }
// CHECK: func.func @for_hoists_entry_conversion(%[[a:.*]]: !additive_i32, %[[b:.*]]: !additive_i32) -> !wires_i32
// CHECK: %[[p:.*]] = secret_sharing.mul %[[a]], %[[b]] : !additive_i32
// CHECK-NEXT: %[[pw:.*]] = mpc.convert %[[p]] : !additive_i32 to !wires_i32
// CHECK: %[[r:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[acc:.*]] = %[[pw]]) -> (!wires_i32) {
// CHECK-NOT: mpc.convert
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[acc]], %[[pw]] : !wires_i32
// CHECK-NEXT: %[[sel:.*]] = garbled_circuit.select %[[lt]], %[[acc]], %[[pw]] : !wires_i32
// CHECK-NEXT: scf.yield %[[sel]] : !wires_i32
// CHECK-NEXT: }
// CHECK-NEXT: return %[[r]] : !wires_i32
func.func @for_hoists_entry_conversion(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %p = arith.muli %a, %b : i32
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %p) -> (i32) {
    %lt = arith.cmpi ult, %acc, %p : i32
    %sel = arith.select %lt, %acc, %p : i32
    scf.yield %sel : i32
  }
  return %r : i32
}

// Multiple independent iter_args (two secret in different schemes, plus one
// public i32 counter) each resolve independently.
// CHECK: func.func @for_independent_iter_args(%[[s0:.*]]: !additive_i32, %[[s1:.*]]: !wires_i32, %[[pub:.*]]: i32, %[[lb:.*]]: index, %[[ub:.*]]: index, %[[step:.*]]: index) -> (!additive_i32, !wires_i32, i32)
// CHECK: %[[res:.*]]:3 = scf.for %{{.*}} = %[[lb]] to %[[ub]] step %[[step]] iter_args(%[[a0:.*]] = %[[s0]], %[[a1:.*]] = %[[s1]], %[[ap:.*]] = %[[pub]]) -> (!additive_i32, !wires_i32, i32) {
// CHECK-NOT: mpc.convert
// CHECK: %[[m0:.*]] = secret_sharing.mul %[[a0]], %[[a0]] : !additive_i32
// CHECK: %[[lt1:.*]] = garbled_circuit.cmp ult, %[[a1]], %[[s1]] : !wires_i32
// CHECK: %[[sel1:.*]] = garbled_circuit.select %[[lt1]], %[[a1]], %[[s1]] : !wires_i32
// CHECK: %[[np:.*]] = arith.addi %[[ap]], %[[pub]] : i32
// CHECK: scf.yield %[[m0]], %[[sel1]], %[[np]] : !additive_i32, !wires_i32, i32
// CHECK: }
// CHECK: return %[[res]]#0, %[[res]]#1, %[[res]]#2 : !additive_i32, !wires_i32, i32
func.func @for_independent_iter_args(
    %s0: i32 {secret.secret}, %s1: i32 {secret.secret}, %pub: i32,
    %lb: index, %ub: index, %step: index) -> (i32, i32, i32) {
  %r0, %r1, %rp = scf.for %i = %lb to %ub step %step
      iter_args(%a0 = %s0, %a1 = %s1, %ap = %pub) -> (i32, i32, i32) {
    %m0 = arith.muli %a0, %a0 : i32
    %lt1 = arith.cmpi ult, %a1, %s1 : i32
    %sel1 = arith.select %lt1, %a1, %s1 : i32
    %np = arith.addi %ap, %pub : i32
    scf.yield %m0, %sel1, %np : i32, i32, i32
  }
  return %r0, %r1, %rp : i32, i32, i32
}

// Nested loops: outer loop (5 iters) computes SS multiplication, inner loop
// (2 iters) computes GC comparison/select. Conversions land in the outer body
// around the inner loop rather than inside the inner loop body.
// CHECK: func.func @nested_for_loops(%[[x:.*]]: !additive_i32, %[[y:.*]]: !wires_i32) -> !additive_i32
// CHECK: %[[outer:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[oa:.*]] = %[[x]]) -> (!additive_i32) {
// CHECK: %[[m:.*]] = secret_sharing.mul %[[oa]], %[[oa]] : !additive_i32
// CHECK-NEXT: %[[mw:.*]] = mpc.convert %[[m]] : !additive_i32 to !wires_i32
// CHECK: %[[inner:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ia:.*]] = %[[mw]]) -> (!wires_i32) {
// CHECK-NOT: mpc.convert
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[ia]], %[[y]] : !wires_i32
// CHECK-NEXT: %[[sel:.*]] = garbled_circuit.select %[[lt]], %[[ia]], %[[y]] : !wires_i32
// CHECK-NEXT: scf.yield %[[sel]] : !wires_i32
// CHECK-NEXT: }
// CHECK-NEXT: %[[inners:.*]] = mpc.convert %[[inner]] : !wires_i32 to !additive_i32
// CHECK-NEXT: scf.yield %[[inners]] : !additive_i32
// CHECK-NEXT: }
// CHECK-NEXT: return %[[outer]] : !additive_i32
func.func @nested_for_loops(%x: i32 {secret.secret}, %y: i32 {secret.secret}) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  %r = scf.for %i = %c0 to %c5 step %c1 iter_args(%a = %x) -> (i32) {
    %m = arith.muli %a, %a : i32
    %ri = scf.for %j = %c0 to %c2 step %c1 iter_args(%b = %m) -> (i32) {
      %lt = arith.cmpi ult, %b, %y : i32
      %sel = arith.select %lt, %b, %y : i32
      scf.yield %sel : i32
    }
    scf.yield %ri : i32
  }
  return %r : i32
}

// `scf.if` with a public condition: `then` produces SS and `else` produces GC,
// followed by a GC comparison. The result picks GC so only the `then` branch
// converts.
// CHECK: func.func @if_converts_mismatched_branch(%[[cond:.*]]: i1, %[[x:.*]]: !additive_i32, %[[y:.*]]: !wires_i32, %[[z:.*]]: !wires_i32) -> !wires_i1
// CHECK: %[[r:.*]] = scf.if %[[cond]] -> (!wires_i32) {
// CHECK-NEXT: %[[m:.*]] = secret_sharing.mul %[[x]], %[[x]] : !additive_i32
// CHECK-NEXT: %[[mw:.*]] = mpc.convert %[[m]] : !additive_i32 to !wires_i32
// CHECK-NEXT: scf.yield %[[mw]] : !wires_i32
// CHECK-NEXT: } else {
// CHECK-NOT: mpc.convert
// CHECK-NEXT: %[[c:.*]] = garbled_circuit.cmp ult, %[[y]], %[[z]] : !wires_i32
// CHECK-NEXT: %[[s:.*]] = garbled_circuit.select %[[c]], %[[y]], %[[z]] : !wires_i32
// CHECK-NEXT: scf.yield %[[s]] : !wires_i32
// CHECK-NEXT: }
// CHECK-NOT: mpc.convert
// CHECK-NEXT: %[[out:.*]] = garbled_circuit.cmp ult, %[[r]], %[[z]] : !wires_i32
// CHECK-NEXT: return %[[out]] : !wires_i1
func.func @if_converts_mismatched_branch(
    %cond: i1, %x: i32 {secret.secret}, %y: i32 {secret.secret}, %z: i32 {secret.secret}) -> i1 {
  %r = scf.if %cond -> (i32) {
    %m = arith.muli %x, %x : i32
    scf.yield %m : i32
  } else {
    %c = arith.cmpi ult, %y, %z : i32
    %s = arith.select %c, %y, %z : i32
    scf.yield %s : i32
  }
  %out = arith.cmpi ult, %r, %z : i32
  return %out : i1
}

// `scf.while` with a public condition: `scf.condition` fans out to both the
// `do` region's block argument and the loop result, which share one scheme.
// CHECK: func.func @while_loop(%[[x:.*]]: !additive_i32, %[[y:.*]]: !wires_i32, %[[cond:.*]]: i1) -> !wires_i1
// CHECK: %[[w:.*]] = scf.while (%[[acc:.*]] = %[[x]]) : (!additive_i32) -> !additive_i32 {
// CHECK-NOT: mpc.convert
// CHECK-NEXT: %[[sq:.*]] = secret_sharing.mul %[[acc]], %[[acc]] : !additive_i32
// CHECK-NEXT: scf.condition(%[[cond]]) %[[sq]] : !additive_i32
// CHECK-NEXT: } do {
// CHECK-NEXT: ^bb0(%[[arg:.*]]: !additive_i32):
// CHECK-NEXT: %[[sum:.*]] = secret_sharing.add %[[arg]], %[[x]] : !additive_i32
// CHECK-NEXT: scf.yield %[[sum]] : !additive_i32
// CHECK-NEXT: }
// CHECK-NEXT: %[[ww:.*]] = mpc.convert %[[w]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[ww]], %[[y]] : !wires_i32
// CHECK-NEXT: return %[[lt]] : !wires_i1
func.func @while_loop(%x: i32 {secret.secret}, %y: i32 {secret.secret}, %cond: i1) -> i1 {
  %w = scf.while (%acc = %x) : (i32) -> (i32) {
    %sq = arith.muli %acc, %acc : i32
    scf.condition(%cond) %sq : i32
  } do {
  ^bb0(%arg: i32):
    %sum = arith.addi %arg, %x : i32
    scf.yield %sum : i32
  }
  %lt = arith.cmpi ult, %w, %y : i32
  return %lt : i1
}

// `scf.for` with a pinned kernel inside a `secret.generic`: unwraps the
// generic, preserves the loop with its public bounds, and inlines the kernel.
// CHECK: func.func @for_pinned_inside_generic(%[[x:.*]]: !wires_i32, %[[lb:.*]]: index, %[[ub:.*]]: index, %[[step:.*]]: index) -> !wires_i32
// CHECK-NOT: secret.generic
// CHECK: %[[r:.*]] = scf.for %{{.*}} = %[[lb]] to %[[ub]] step %[[step]] iter_args(%[[acc:.*]] = %[[x]]) -> (!wires_i32) {
// CHECK-NEXT: %[[p:.*]] = garbled_circuit.mul %[[acc]], %[[acc]] : !wires_i32
// CHECK-NEXT: scf.yield %[[p]] : !wires_i32
// CHECK-NEXT: }
// CHECK-NEXT: return %[[r]] : !wires_i32
func.func @for_pinned_inside_generic(
    %x: !secret.secret<i32>, %lb: index, %ub: index, %step: index) -> !secret.secret<i32> {
  %0 = secret.generic(%x: !secret.secret<i32>, %lb: index, %ub: index, %step: index) {
  ^body(%in: i32, %l: index, %u: index, %s: index):
    %r = scf.for %i = %l to %u step %s iter_args(%acc = %in) -> (i32) {
      %p = arith.muli %acc, %acc {mpc.kernel = #mpc.kernel<@mul_garbled>} : i32
      scf.yield %p : i32
    }
    secret.yield %r : i32
  } -> !secret.secret<i32>
  return %0 : !secret.secret<i32>
}

// `scf.for` accumulator initialized to a public constant `0`: lifts `0` once
// before the loop via `mpc.assign_scheme` -> `mpc.from_public` with zero
// conversions inside the loop.
// ANNOT: func.func @for_public_zero_init(%[[x:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[y:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}) -> (i32 {mpc.scheme = #mpc.scheme<"secret_sharing">})
// ANNOT: %[[z:.*]] = arith.constant 0 : i32
// ANNOT-NEXT: %[[zs:.*]] = mpc.assign_scheme %[[z]] : i32 to #mpc.scheme<"secret_sharing">
// ANNOT: %[[r:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[acc:.*]] = %[[zs]]) -> (i32) {
// ANNOT-NOT: mpc.assign_scheme
// ANNOT-NEXT: %[[p:.*]] = arith.muli %[[x]], %[[y]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[s:.*]] = arith.addi %[[acc]], %[[p]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: scf.yield %[[s]] : i32
// ANNOT-NEXT: }
// CHECK: func.func @for_public_zero_init(%[[x:.*]]: !additive_i32, %[[y:.*]]: !additive_i32) -> !additive_i32
// CHECK: %[[z:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[zs:.*]] = mpc.from_public %[[z]] : i32 -> !additive_i32
// CHECK: %[[r:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[acc:.*]] = %[[zs]]) -> (!additive_i32) {
// CHECK-NOT: mpc.from_public
// CHECK-NEXT: %[[p:.*]] = secret_sharing.mul %[[x]], %[[y]] : !additive_i32
// CHECK-NEXT: %[[s:.*]] = secret_sharing.add %[[acc]], %[[p]] : !additive_i32
// CHECK-NEXT: scf.yield %[[s]] : !additive_i32
// CHECK-NEXT: }
// CHECK-NEXT: return %[[r]] : !additive_i32
func.func @for_public_zero_init(%x: i32 {secret.secret}, %y: i32 {secret.secret}) -> i32 {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %zero) -> (i32) {
    %p = arith.muli %x, %y : i32
    %s = arith.addi %acc, %p : i32
    scf.yield %s : i32
  }
  return %r : i32
}

// `scf.if` yielding a secret in one branch and a public constant in the other
// lifts the public constant into the chosen scheme.
// CHECK: func.func @if_secret_and_public(%[[c:.*]]: i1, %[[a:.*]]: !additive_i32, %[[b:.*]]: i32) -> !additive_i32
// CHECK-NEXT: %[[bs:.*]] = mpc.from_public %[[b]] : i32 -> !additive_i32
// CHECK-NEXT: %[[r:.*]] = scf.if %[[c]] -> (!additive_i32) {
// CHECK-NEXT: scf.yield %[[a]] : !additive_i32
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[bs]] : !additive_i32
// CHECK-NEXT: }
// CHECK-NEXT: return %[[r]] : !additive_i32
func.func @if_secret_and_public(%c: i1, %a: i32 {secret.secret}, %b: i32) -> i32 {
  %r = scf.if %c -> (i32) {
    scf.yield %a : i32
  } else {
    scf.yield %b : i32
  }
  return %r : i32
}
