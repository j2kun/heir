// RUN: heir-opt --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-implement-kernels %s | FileCheck %s
// RUN: heir-opt --mpc-partition="round-latency=20000.0 bandwidth-weight=0.01" --mpc-implement-kernels %s | FileCheck %s --check-prefix=WAN

// Pure arithmetic polynomial f(a, b) = a * a * b + b chooses secret sharing
// under the default LAN model.
// ANNOT: func.func @polynomial(%[[a:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[b:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}) -> (i32 {mpc.scheme = #mpc.scheme<"secret_sharing">})
// ANNOT-NEXT: %[[sq:.*]] = arith.muli %[[a]], %[[a]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[p:.*]] = arith.muli %[[sq]], %[[b]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[r:.*]] = arith.addi %[[p]], %[[b]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: return %[[r]] : i32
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
// ANNOT: func.func @add_then_cmp(%[[a:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}, %[[b:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}, %[[c:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}) -> (i1 {mpc.scheme = #mpc.scheme<"garbled_circuit">})
// ANNOT-NEXT: %[[sum:.*]] = arith.addi %[[a]], %[[b]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: %[[lt:.*]] = arith.cmpi ult, %[[sum]], %[[c]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: return %[[lt]] : i1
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
// ANNOT: func.func @shared_conversion(%[[a:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[b:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}, %[[c:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}, %[[d:.*]]: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">, secret.secret}) -> (i1 {mpc.scheme = #mpc.scheme<"garbled_circuit">}, i1 {mpc.scheme = #mpc.scheme<"garbled_circuit">})
// ANNOT-NEXT: %[[prod:.*]] = arith.muli %[[a]], %[[b]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[prod_w:.*]] = mpc.convert_scheme %[[prod]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT-NEXT: %[[lt0:.*]] = arith.cmpi ult, %[[prod_w]], %[[c]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: %[[lt1:.*]] = arith.cmpi ult, %[[prod_w]], %[[d]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: return %[[lt0]], %[[lt1]] : i1, i1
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
// ANNOT: func.func @nearest_neighbor_unpinned(
// ANNOT-COUNT-2: mpc.convert_scheme %{{.*}} : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT: arith.cmpi ult, %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT: arith.select %{{.*}}, %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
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

// `secret.generic` regions stay intact after `--mpc-partition` (with
// `mpc.convert_scheme` placed inside the body) and are unwrapped into scheme
// ops by `--mpc-implement-kernels`.
// ANNOT: func.func @secret_generic(%[[a:.*]]: !secret.secret<i32> {mpc.scheme = #mpc.scheme<"secret_sharing">}, %[[b:.*]]: !secret.secret<i32> {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> (!secret.secret<i1> {mpc.scheme = #mpc.scheme<"garbled_circuit">})
// ANNOT: secret.generic(%[[a]]: !secret.secret<i32>, %[[b]]: !secret.secret<i32>)
// ANNOT: ^body(%[[x:.*]]: i32, %[[y:.*]]: i32):
// ANNOT-NEXT: %[[x_gc:.*]] = mpc.convert_scheme %[[x]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT-NEXT: %[[p:.*]] = arith.muli %[[x]], %[[y]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[p_gc:.*]] = mpc.convert_scheme %[[p]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT-NEXT: %[[c:.*]] = arith.cmpi ult, %[[p_gc]], %[[x_gc]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: secret.yield %[[c]] : i1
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
// ANNOT: func.func @plaintext(%[[a:.*]]: i32, %[[b:.*]]: i32) -> i32
// ANNOT-NEXT: %[[s:.*]] = arith.addi %[[a]], %[[b]] : i32
// ANNOT-NEXT: return %[[s]] : i32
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

// Secret multiplication by a public constant stays in secret sharing (free
// local scaling in ABY) and inserts `mpc.assign_scheme` -> `mpc.from_public`.
// ANNOT: func.func @mul_by_public_const(%[[x:.*]]: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret}) -> (i32 {mpc.scheme = #mpc.scheme<"secret_sharing">})
// ANNOT-NEXT: %[[c5:.*]] = arith.constant 5 : i32
// ANNOT-NEXT: %[[c5_ss:.*]] = mpc.assign_scheme %[[c5]] : i32 to #mpc.scheme<"secret_sharing">
// ANNOT-NEXT: %[[p:.*]] = arith.muli %[[x]], %[[c5_ss]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: return %[[p]] : i32
// CHECK: func.func @mul_by_public_const(%[[x:.*]]: !additive_i32) -> !additive_i32
// CHECK-NEXT: %[[c5:.*]] = arith.constant 5 : i32
// CHECK-NEXT: %[[c5_ss:.*]] = mpc.from_public %[[c5]] : i32 -> !additive_i32
// CHECK-NEXT: %[[p:.*]] = secret_sharing.mul %[[x]], %[[c5_ss]] : !additive_i32
// CHECK-NEXT: return %[[p]] : !additive_i32
func.func @mul_by_public_const(%x: i32 {secret.secret}) -> i32 {
  %c5 = arith.constant 5 : i32
  %p = arith.muli %x, %c5 : i32
  return %p : i32
}

// Party-annotated 2PC entry point: preserves cleartext function signature and
// lowers party boundaries to `mpc.input` / `mpc.reveal`.
// ANNOT: func.func @party_io_mixed(%[[a:.*]]: i32 {mpc.party = #mpc.party<"server">, mpc.scheme = #mpc.scheme<"secret_sharing">}, %[[b:.*]]: i32 {mpc.party = #mpc.party<"client">, mpc.scheme = #mpc.scheme<"secret_sharing">}, %[[c:.*]]: i32 {mpc.party = #mpc.party<"client">, mpc.scheme = #mpc.scheme<"garbled_circuit">}) -> (i32 {mpc.party = #mpc.party<"all">, mpc.scheme = #mpc.scheme<"garbled_circuit">})
// ANNOT-NEXT: %[[p:.*]] = arith.muli %[[a]], %[[b]] {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
// ANNOT-NEXT: %[[pw:.*]] = mpc.convert_scheme %[[p]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT-NEXT: %[[lt:.*]] = arith.cmpi ult, %[[pw]], %[[c]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: %[[sel:.*]] = arith.select %[[lt]], %[[pw]], %[[c]] {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i32
// ANNOT-NEXT: return %[[sel]] : i32
// CHECK: func.func @party_io_mixed(%[[a:.*]]: i32, %[[b:.*]]: i32, %[[c:.*]]: i32) -> i32
// CHECK-NEXT: %[[ai:.*]] = mpc.input %[[a]] : i32 -> !additive_i32 from #mpc.party<"server">
// CHECK-NEXT: %[[bi:.*]] = mpc.input %[[b]] : i32 -> !additive_i32 from #mpc.party<"client">
// CHECK-NEXT: %[[ci:.*]] = mpc.input %[[c]] : i32 -> !wires_i32 from #mpc.party<"client">
// CHECK-NEXT: %[[p:.*]] = secret_sharing.mul %[[ai]], %[[bi]] : !additive_i32
// CHECK-NEXT: %[[pw:.*]] = mpc.convert %[[p]] : !additive_i32 to !wires_i32
// CHECK-NEXT: %[[lt:.*]] = garbled_circuit.cmp ult, %[[pw]], %[[ci]] : !wires_i32
// CHECK-NEXT: %[[sel:.*]] = garbled_circuit.select %[[lt]], %[[pw]], %[[ci]] : !wires_i32
// CHECK-NEXT: %[[out:.*]] = mpc.reveal %[[sel]] : !wires_i32 -> i32 to #mpc.party<"all">
// CHECK-NEXT: return %[[out]] : i32
func.func @party_io_mixed(
    %a: i32 {mpc.party = #mpc.party<"server">},
    %b: i32 {mpc.party = #mpc.party<"client">},
    %c: i32 {mpc.party = #mpc.party<"client">})
    -> (i32 {mpc.party = #mpc.party<"all">}) {
  %p = arith.muli %a, %b : i32
  %lt = arith.cmpi ult, %p, %c : i32
  %sel = arith.select %lt, %p, %c : i32
  return %sel : i32
}
