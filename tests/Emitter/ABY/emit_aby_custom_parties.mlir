// RUN: heir-translate --emit-aby --aby-server-party=alice --aby-client-party=bob %s | FileCheck %s
// RUN: heir-translate --emit-aby-header --aby-server-party=alice --aby-client-party=bob %s | FileCheck %s --check-prefix=HEADER

!additive = !secret_sharing.additive<i32>

// HEADER: uint32_t alice_bob_sum(ABYParty* party, e_role role, uint32_t v0, uint32_t v1);
// CHECK: uint32_t alice_bob_sum(ABYParty* party, e_role role, uint32_t [[a:.*]], uint32_t [[b:.*]]) {
// CHECK: share* [[as:.*]] = ac->PutINGate([[a]], 32, SERVER);
// CHECK: share* [[bs:.*]] = ac->PutINGate([[b]], 32, CLIENT);
// CHECK: share* [[sum:.*]] = ac->PutADDGate([[as]], [[bs]]);
// CHECK: share* out_share_[[out:.*]] = ac->PutOUTGate([[sum]], SERVER);
// CHECK: party->ExecCircuit();
// CHECK: uint32_t [[out]] = (role == SERVER) ? out_share_[[out]]->get_clear_value<uint32_t>() : static_cast<uint32_t>(0);
// CHECK: return [[out]];
func.func @alice_bob_sum(%a: i32, %b: i32) -> i32 {
  %as = mpc.input %a : i32 -> !additive from #mpc.party<"alice">
  %bs = mpc.input %b : i32 -> !additive from #mpc.party<"bob">
  %sum = secret_sharing.add %as, %bs : !additive
  %out = mpc.reveal %sum : !additive -> i32 to #mpc.party<"alice">
  return %out : i32
}
