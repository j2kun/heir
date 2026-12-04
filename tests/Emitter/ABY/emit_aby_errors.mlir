// RUN: heir-translate --emit-aby --verify-diagnostics --split-input-file %s

func.func @unknown_party(%x: i32) -> i32 {
  // expected-error@+1 {{unknown party 'charlie' for ABY codegen (expected 'server', 'client')}}
  %s = mpc.input %x : i32 -> !secret_sharing.additive<i32> from #mpc.party<"charlie">
  %out = mpc.reveal %s : !secret_sharing.additive<i32> -> i32 to #mpc.party<"all">
  return %out : i32
}

// -----

// expected-error@+1 {{function mixes mpc.input/mpc.reveal with secret share arguments or results}}
func.func @mixed_boundary(%x: !secret_sharing.additive<i32>, %y: i32) -> i32 {
  %ys = mpc.input %y : i32 -> !secret_sharing.additive<i32> from #mpc.party<"client">
  %s = secret_sharing.add %x, %ys : !secret_sharing.additive<i32>
  %out = mpc.reveal %s : !secret_sharing.additive<i32> -> i32 to #mpc.party<"all">
  return %out : i32
}

// -----

func.func @mixed_arith_bitwidths(%x: !secret_sharing.additive<i16>, %y: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  // expected-error@-1 {{ABY ArithmeticCircuit supports only one bitwidth per ABYParty, but function uses both i16 and i32 additive shares}}
  return %y : !secret_sharing.additive<i32>
}

// -----

func.func @arith_i1_unsupported(%x: !secret_sharing.additive<i1>) -> !secret_sharing.additive<i1> {
  // expected-error@-1 {{ABY arithmetic sharing only supports 8, 16, 32, or 64-bit integers, got '!secret_sharing.additive<i1>'}}
  return %x : !secret_sharing.additive<i1>
}

// -----

func.func @mid_circuit_reveal_used_by_arith(%x: i32) -> i32 {
  %s = mpc.input %x : i32 -> !secret_sharing.additive<i32> from #mpc.party<"server">
  // expected-error@+1 {{ABY codegen only supports mpc.reveal consumed by func.return}}
  %r = mpc.reveal %s : !secret_sharing.additive<i32> -> i32 to #mpc.party<"all">
  %c1 = arith.constant 1 : i32
  %sum = arith.addi %r, %c1 : i32
  return %sum : i32
}

// -----

func.func @mid_circuit_reveal_in_if(%x: i32, %cond: i1) -> i32 {
  %s = mpc.input %x : i32 -> !secret_sharing.additive<i32> from #mpc.party<"server">
  %r = scf.if %cond -> (i32) {
    // expected-error@+1 {{ABY codegen only supports mpc.reveal at the top level of a function}}
    %v = mpc.reveal %s : !secret_sharing.additive<i32> -> i32 to #mpc.party<"all">
    scf.yield %v : i32
  } else {
    %z = arith.constant 0 : i32
    scf.yield %z : i32
  }
  return %r : i32
}

// -----

func.func @unlowered_convert_scheme(%x: i32) -> i32 {
  // expected-error@+1 {{'mpc.convert_scheme' op unsupported op for ABY codegen}}
  %0 = mpc.convert_scheme %x : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  return %0 : i32
}
