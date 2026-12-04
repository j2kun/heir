// RUN: heir-opt --mpc-implement-kernels --verify-diagnostics --split-input-file %s

// expected-error@+1 {{secret argument #0 has no 'mpc.scheme' annotation}}
func.func @missing_arg_scheme(%a: i32 {secret.secret}) -> i32 {
  return %a : i32
}

// -----

func.func @unannotated_secret_op(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> i32 {
  // expected-error@+1 {{secret operation has neither 'mpc.scheme' nor 'mpc.kernel'}}
  %s = arith.addi %a, %b : i32
  return %s : i32
}

// -----

mpc.kernel @mul_ss(%a: !secret_sharing.additive<i32>, %b: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %a, %b : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @unresolved_kernel_candidates(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> i32 {
  // expected-error@+1 {{has unresolved 'mpc.kernel_candidates'}}
  %p = arith.muli %a, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[@mul_ss]>} : i32
  return %p : i32
}

// -----

func.func @operand_scheme_mismatch(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">}) -> i32 {
  // expected-error@+1 {{operand #1 has type '!garbled_circuit.wires<i32>', but op requires scheme 'secret_sharing'}}
  %s = arith.addi %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  return %s : i32
}

// -----

mpc.kernel @mul_gc(%a: !garbled_circuit.wires<i32>, %b: !garbled_circuit.wires<i32>) -> !garbled_circuit.wires<i32> {
  %0 = garbled_circuit.mul %a, %b : !garbled_circuit.wires<i32>
  mpc.yield %0 : !garbled_circuit.wires<i32>
}

func.func @kernel_operand_type_mismatch(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> i32 {
  // expected-error@+1 {{operand #0 has type '!secret_sharing.additive<i32>', but kernel '@mul_gc' expects '!garbled_circuit.wires<i32>'}}
  %p = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@mul_gc>} : i32
  return %p : i32
}

// -----

func.func @convert_scheme_source_mismatch(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> i32 {
  // expected-error@+1 {{operand has type '!secret_sharing.additive<i32>', which does not match source scheme 'garbled_circuit'}}
  %0 = mpc.convert_scheme %a : i32 from #mpc.scheme<"garbled_circuit"> to #mpc.scheme<"secret_sharing">
  return %0 : i32
}

// -----

func.func @cmp_in_secret_sharing(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">}) -> i1 {
  // expected-error@+1 {{cannot be implemented in built-in scheme 'secret_sharing'}}
  %c = arith.cmpi ult, %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  return %c : i1
}

// -----

func.func @return_scheme_mismatch(
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">})
    -> (i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">}) {
  // expected-error@+1 {{return value #0 has type '!secret_sharing.additive<i32>', but function result #0 requires scheme 'garbled_circuit'}}
  return %a : i32
}

// -----

func.func @if_branch_scheme_mismatch(
    %cond: i1,
    %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %b: i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">}) -> i32 {
  %r = scf.if %cond -> (i32) {
    scf.yield %a : i32
  } else {
    // expected-error@+1 {{forwarding operand #0 has type '!garbled_circuit.wires<i32>', which disagrees with incoming type '!secret_sharing.additive<i32>'}}
    scf.yield %b : i32
  }
  return %r : i32
}

// -----

func.func @for_backedge_scheme_mismatch(
    %x: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">},
    %lb: index, %ub: index, %step: index) -> i32 {
  %r = scf.for %i = %lb to %ub step %step iter_args(%acc = %x) -> (i32) {
    %w = mpc.convert_scheme %acc : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
    // expected-error@+1 {{forwarding operand #0 has type '!garbled_circuit.wires<i32>', which disagrees with incoming type '!secret_sharing.additive<i32>'}}
    scf.yield %w : i32
  }
  return %r : i32
}

// -----

// expected-error@+1 {{secret argument #0 has no 'mpc.scheme' annotation}}
func.func @party_arg_missing_scheme(%a: i32 {mpc.party = #mpc.party<"server">}) -> i32 {
  return %a : i32
}

// -----

func.func @party_result_not_mpc(%a: i32) -> (i32 {mpc.party = #mpc.party<"all">}) {
  // expected-error@+1 {{return value #0 has non-MPC type 'i32', but function result #0 carries 'mpc.party'}}
  return %a : i32
}

// -----

func.func @assign_scheme_unknown(%a: i32) -> i32 {
  // expected-error@+1 {{unknown mpc.scheme 'bogus'}}
  %0 = mpc.assign_scheme %a : i32 to #mpc.scheme<"bogus">
  return %0 : i32
}
