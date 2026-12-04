// RUN: heir-opt --mpc-partition --verify-diagnostics --split-input-file %s

func.func @unsupported_op(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  // expected-error@+1 {{unsupported secret operation in MPC partitioning}}
  %q = arith.divsi %a, %b : i32
  return %q : i32
}

// -----

// expected-error@+1 {{secret argument #0 has type 'f32', but MPC partitioning currently supports only signless integer scalars and statically shaped ranked tensors thereof}}
func.func @non_integer_secret(%a: f32 {secret.secret}, %b: f32 {secret.secret}) -> f32 {
  %s = arith.addf %a, %b : f32
  return %s : f32
}

// -----

// expected-error@+1 {{argument #0 already has MPC type '!secret_sharing.additive<i32>' and cannot also carry 'mpc.party'}}
func.func @party_on_concrete_mpc_arg(%a: !secret_sharing.additive<i32> {mpc.party = #mpc.party<"server">}) -> !secret_sharing.additive<i32> {
  return %a : !secret_sharing.additive<i32>
}

// -----

mpc.kernel @takes_cleartext(%a: i32, %b: i32) -> i32 {
  %s = arith.addi %a, %b : i32
  mpc.yield %s : i32
}

func.func @pinned_implicit_reveal(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  // expected-error@+1 {{operand #0 is secret, but pinned kernel '@takes_cleartext' expects non-MPC type 'i32' (implicit reveal is not supported)}}
  %s = arith.addi %a, %b {mpc.kernel = #mpc.kernel<@takes_cleartext>} : i32
  return %s : i32
}

// -----

mpc.kernel @takes_shared(%a: !secret_sharing.additive<i32>, %b: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %s = secret_sharing.add %a, %b : !secret_sharing.additive<i32>
  mpc.yield %s : !secret_sharing.additive<i32>
}

func.func @pinned_non_secret_operand(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{operand #0 is not secret, but pinned kernel '@takes_shared' expects MPC type '!secret_sharing.additive<i32>'}}
  %s = arith.addi %a, %b {mpc.kernel = #mpc.kernel<@takes_shared>} : i32
  return %s : i32
}

// -----

func.func @secret_if_condition(%c: i1 {secret.secret}, %a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  // expected-error@+1 {{secret control-flow operand #0 is not supported in MPC partitioning}}
  %r = scf.if %c -> (i32) {
    scf.yield %a : i32
  } else {
    scf.yield %b : i32
  }
  return %r : i32
}

// -----

func.func @secret_while_condition(%x: i32 {secret.secret}, %y: i32 {secret.secret}) -> i32 {
  %r = scf.while (%acc = %x) : (i32) -> (i32) {
    %c = arith.cmpi ult, %acc, %y : i32
    // expected-error@+1 {{secret control-flow operand #0 is not supported in MPC partitioning}}
    scf.condition(%c) %acc : i32
  } do {
  ^bb0(%arg: i32):
    scf.yield %arg : i32
  }
  return %r : i32
}

// -----

// expected-error@+1 {{secret argument #0 has type 'f32', but MPC partitioning currently supports only signless integer scalars and statically shaped ranked tensors thereof}}
func.func @non_integer_party_arg(%a: f32 {mpc.party = #mpc.party<"server">}) -> f32 {
  return %a : f32
}

// -----

func.func @unknown_scheme_on_op(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
  // expected-error@+1 {{unknown mpc.scheme 'bogus'}}
  %s = arith.addi %a, %b {mpc.scheme = #mpc.scheme<"bogus">} : i32
  return %s : i32
}

// -----

func.func @unsupported_scheme_for_cmp(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i1 {
  // expected-error@+1 {{cannot be implemented with built-in scheme 'secret_sharing'}}
  %c = arith.cmpi ult, %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  return %c : i1
}

// -----

// expected-error@+1 {{argument #0 has type '!secret_sharing.additive<i32>' (scheme 'secret_sharing'), which conflicts with mpc.scheme 'garbled_circuit'}}
func.func @conflicting_arg_scheme(%a: !secret_sharing.additive<i32> {mpc.scheme = #mpc.scheme<"garbled_circuit">}) -> !secret_sharing.additive<i32> {
  return %a : !secret_sharing.additive<i32>
}
