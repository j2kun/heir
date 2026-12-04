// RUN: heir-translate --emit-aby %s | FileCheck %s
// RUN: heir-translate --emit-aby-header %s | FileCheck %s --check-prefix=HEADER
// RUN: heir-translate --emit-aby --aby-server-party=server --aby-client-party=client %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>
!wire = !garbled_circuit.wires<i1>
!wires16 = !garbled_circuit.wires<i16>
!wires64 = !garbled_circuit.wires<i64>

// Kernel definitions are ignored during ABY codegen.
// CHECK-NOT: mul_shared
// HEADER-NOT: mul_shared
mpc.kernel @mul_shared(%lhs: !additive, %rhs: !additive) -> !additive {
  %0 = secret_sharing.mul %lhs, %rhs : !additive
  mpc.yield %0 : !additive
}

// HEADER: #pragma once
// HEADER: #include "abycore/aby/abyparty.h"
// HEADER: uint32_t mixed_entry(ABYParty* party, e_role role, uint32_t v0, uint32_t v1, uint32_t v2);
// HEADER: share* circuit_helper(ArithmeticCircuit* ac, BooleanCircuit* yc, BooleanCircuit* bc, share* v0, share* v1);
// HEADER: std::tuple<uint32_t, bool> multi_reveal_and_signed_cmp(ABYParty* party, e_role role, uint32_t v0, uint32_t v1);
// HEADER: uint32_t loop_and_branch(ABYParty* party, e_role role, uint32_t v0, bool v1, int64_t v2);
// HEADER: share* non_32bit_yao(ArithmeticCircuit* ac, BooleanCircuit* yc, BooleanCircuit* bc, share* v0, share* v1, share* v2, share* v3);

// CHECK: #include "abycore/aby/abyparty.h"
// CHECK: #include "abycore/circuit/arithmeticcircuits.h"
// CHECK: #include "abycore/circuit/booleancircuits.h"
// CHECK: #include "abycore/circuit/share.h"
// CHECK: #include "abycore/sharing/sharing.h"

// Entry-point 2PC function with mixed arithmetic & Yao, public constant,
// A->Y and Y->A conversions (including G_IN guard on direct input Y->A),
// PutOUTGate, ExecCircuit, and get_clear_value.
// CHECK: uint32_t mixed_entry(ABYParty* party, e_role role, uint32_t [[a:.*]], uint32_t [[b:.*]], uint32_t [[c:.*]]) {
// CHECK: std::vector<Sharing*>& sharings = party->GetSharings();
// CHECK: auto* ac = static_cast<ArithmeticCircuit*>(sharings[S_ARITH]->GetCircuitBuildRoutine());
// CHECK: auto* yc = static_cast<BooleanCircuit*>(sharings[S_YAO]->GetCircuitBuildRoutine());
// CHECK: auto* bc = static_cast<BooleanCircuit*>(sharings[S_BOOL]->GetCircuitBuildRoutine());
// CHECK: assert(ac->GetShareBitLen() == 32);
// CHECK: share* [[as:.*]] = ac->PutINGate([[a]], 32, SERVER);
// CHECK: share* [[bs:.*]] = yc->PutINGate([[b]], 32, CLIENT);
// CHECK: share* [[k:.*]] = ac->PutCONSGate(static_cast<uint64_t>([[c]]), 32);
// Direct Y->A of an mpc.input neutralizes G_IN via XOR with 0.
// CHECK: share* [[guard:.*]] = yc->PutXORGate([[bs]], yc->PutCONSGate(static_cast<uint64_t>(0), 32));
// CHECK: share* [[ba:.*]] = ac->PutY2AGate([[guard]], bc);
// CHECK: share* [[prod:.*]] = ac->PutMULGate([[as]], [[ba]]);
// CHECK: share* [[sum:.*]] = ac->PutADDGate([[prod]], [[k]]);
// CHECK: share* [[sumw:.*]] = yc->PutA2YGate([[sum]]);
// CHECK: share* [[lt:.*]] = yc->PutGTGate([[bs]], [[sumw]]);
// CHECK: share* [[sel:.*]] = yc->PutMUXGate([[sumw]], [[bs]], [[lt]]);
// CHECK: share* out_share_[[out:.*]] = yc->PutOUTGate([[sel]], ALL);
// CHECK: party->ExecCircuit();
// CHECK: uint32_t [[out]] = out_share_[[out]]->get_clear_value<uint32_t>();
// CHECK: return [[out]];
func.func @mixed_entry(%a: i32, %b: i32, %c: i32) -> i32 {
  %as = mpc.input %a : i32 -> !additive from #mpc.party<"server">
  %bs = mpc.input %b : i32 -> !wires from #mpc.party<"client">
  %k = mpc.from_public %c : i32 -> !additive
  %ba = mpc.convert %bs : !wires to !additive
  %prod = secret_sharing.mul %as, %ba : !additive
  %sum = secret_sharing.add %prod, %k : !additive
  %sumw = mpc.convert %sum : !additive to !wires
  %lt = garbled_circuit.cmp ult, %sumw, %bs : !wires
  %sel = garbled_circuit.select %lt, %sumw, %bs : !wires
  %out = mpc.reveal %sel : !wires -> i32 to #mpc.party<"all">
  return %out : i32
}

// Circuit-only subfunction: no ExecCircuit, takes (ac, yc, bc, ...).
// CHECK: share* circuit_helper(ArithmeticCircuit* ac, BooleanCircuit* yc, BooleanCircuit* bc, share* [[x:.*]], share* [[y:.*]]) {
// CHECK-NOT: ExecCircuit
// CHECK: assert(ac->GetShareBitLen() == 32);
// CHECK: share* [[d:.*]] = ac->PutSUBGate([[x]], [[y]]);
// CHECK: share* [[dw:.*]] = yc->PutA2YGate([[d]]);
// CHECK: return [[dw]];
func.func @circuit_helper(%x: !additive, %y: !additive) -> !wires {
  %d = secret_sharing.sub %x, %y : !additive
  %dw = mpc.convert %d : !additive to !wires
  return %dw : !wires
}

// Multiple reveals (one to SERVER, one i1 to CLIENT) and signed comparison.
// CHECK: std::tuple<uint32_t, bool> multi_reveal_and_signed_cmp(ABYParty* party, e_role role, uint32_t [[a:.*]], uint32_t [[b:.*]]) {
// CHECK: share* [[aw:.*]] = yc->PutINGate([[a]], 32, SERVER);
// CHECK: share* [[bw:.*]] = yc->PutINGate([[b]], 32, CLIENT);
// CHECK: share* [[mask:.*]] = yc->PutCONSGate(static_cast<uint64_t>(2147483648ULL), 32);
// CHECK: share* [[as:.*]] = yc->PutXORGate([[aw]], [[mask]]);
// CHECK: share* [[bs:.*]] = yc->PutXORGate([[bw]], [[mask]]);
// CHECK: share* [[sle:.*]] = yc->PutINVGate(yc->PutGTGate([[as]], [[bs]]));
// CHECK: share* [[res:.*]] = yc->PutMUXGate([[aw]], [[bw]], [[sle]]);
// CHECK: share* out_share_[[r0:.*]] = yc->PutOUTGate([[res]], SERVER);
// CHECK: share* out_share_[[r1:.*]] = yc->PutOUTGate([[sle]], CLIENT);
// CHECK: party->ExecCircuit();
// CHECK: uint32_t [[r0]] = (role == SERVER) ? out_share_[[r0]]->get_clear_value<uint32_t>() : static_cast<uint32_t>(0);
// CHECK: bool [[r1]] = (role == CLIENT) ? static_cast<bool>(out_share_[[r1]]->get_clear_value<uint8_t>() & 1) : static_cast<bool>(0);
// CHECK: return std::make_tuple([[r0]], [[r1]]);
func.func @multi_reveal_and_signed_cmp(%a: i32, %b: i32) -> (i32, i1) {
  %aw = mpc.input %a : i32 -> !wires from #mpc.party<"server">
  %bw = mpc.input %b : i32 -> !wires from #mpc.party<"client">
  %sle = garbled_circuit.cmp sle, %aw, %bw : !wires
  %res = garbled_circuit.select %sle, %aw, %bw : !wires
  %r0 = mpc.reveal %res : !wires -> i32 to #mpc.party<"server">
  %r1 = mpc.reveal %sle : !wire -> i1 to #mpc.party<"client">
  return %r0, %r1 : i32, i1
}

// Structured control flow: scf.for + scf.if + scf.while.
// CHECK: uint32_t loop_and_branch(ABYParty* party, e_role role, uint32_t [[x:.*]], bool [[cond:.*]], int64_t [[n:.*]]) {
// CHECK: for (int64_t {{.*}} = {{.*}}; {{.*}} < [[n]]; {{.*}} += {{.*}}) {
// CHECK: ac->PutADDGate(
// CHECK: if ([[cond]]) {
// CHECK: } else {
// CHECK: while (true) {
// CHECK: break;
// CHECK: party->ExecCircuit();
func.func @loop_and_branch(%x: i32, %cond: i1, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i32
  %xs = mpc.input %x : i32 -> !additive from #mpc.party<"server">
  %zs = mpc.from_public %z : i32 -> !additive
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zs) -> (!additive) {
    %next = secret_sharing.add %acc, %xs : !additive
    scf.yield %next : !additive
  }
  %picked = scf.if %cond -> (!additive) {
    scf.yield %sum : !additive
  } else {
    scf.yield %xs : !additive
  }
  %c_false = arith.constant false
  %w = scf.while (%wa = %picked) : (!additive) -> (!additive) {
    scf.condition(%c_false) %wa : !additive
  } do {
  ^bb0(%after: !additive):
    scf.yield %after : !additive
  }
  %out = mpc.reveal %w : !additive -> i32 to #mpc.party<"all">
  return %out : i32
}

// Non-32-bit Yao arithmetic uses exact bitwidth wire-vector overloads.
// CHECK: share* non_32bit_yao(ArithmeticCircuit* ac, BooleanCircuit* yc, BooleanCircuit* bc, share* [[a16:.*]], share* [[b16:.*]], share* [[a64:.*]], share* [[b64:.*]]) {
// CHECK: new boolshare(yc->PutAddGate([[a16]]->get_wires(), [[b16]]->get_wires(), false), yc);
// CHECK: new boolshare(yc->PutSUBGate({{.*}}->get_wires(), [[b16]]->get_wires(), 16), yc);
// CHECK: new boolshare(yc->PutMulGate([[a64]]->get_wires(), [[b64]]->get_wires(), 64), yc);
func.func @non_32bit_yao(%a16: !wires16, %b16: !wires16, %a64: !wires64, %b64: !wires64) -> !wires64 {
  %s16 = garbled_circuit.add %a16, %b16 : !wires16
  %d16 = garbled_circuit.sub %s16, %b16 : !wires16
  %p64 = garbled_circuit.mul %a64, %b64 : !wires64
  return %p64 : !wires64
}
