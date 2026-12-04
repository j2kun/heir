// RUN: heir-opt --verify-diagnostics --split-input-file %s

//===----------------------------------------------------------------------===//
// mpc.convert
//===----------------------------------------------------------------------===//

func.func @convert_changes_cleartext_type(%x: !secret_sharing.additive<i32>) -> !garbled_circuit.wires<i1> {
  // expected-error@+1 {{'mpc.convert' op requires input and output to represent the same cleartext type, but '!secret_sharing.additive<i32>' represents 'i32' and '!garbled_circuit.wires<i1>' represents 'i1'}}
  %0 = mpc.convert %x : !secret_sharing.additive<i32> to !garbled_circuit.wires<i1>
  return %0 : !garbled_circuit.wires<i1>
}

// -----

func.func @convert_from_cleartext(%x: i32) -> !garbled_circuit.wires<i32> {
  // expected-error@+1 {{'mpc.convert' op operand #0 must be MPCTypeInterface instance or ranked tensor of MPCTypeInterface instance values, but got 'i32'}}
  %0 = mpc.convert %x : i32 to !garbled_circuit.wires<i32>
  return %0 : !garbled_circuit.wires<i32>
}

// -----

func.func @convert_to_cleartext(%x: !garbled_circuit.wires<i32>) -> i32 {
  // expected-error@+1 {{'mpc.convert' op result #0 must be MPCTypeInterface instance or ranked tensor of MPCTypeInterface instance values, but got 'i32'}}
  %0 = mpc.convert %x : !garbled_circuit.wires<i32> to i32
  return %0 : i32
}

// -----

//===----------------------------------------------------------------------===//
// mpc.kernel and mpc.yield
//===----------------------------------------------------------------------===//

mpc.kernel @yield_wrong_type(%a: !secret_sharing.additive<i32>) -> !garbled_circuit.wires<i32> {
  // expected-error@+1 {{'mpc.yield' op yields values of types ('!secret_sharing.additive<i32>'), but the enclosing kernel '@yield_wrong_type' returns ('!garbled_circuit.wires<i32>')}}
  mpc.yield %a : !secret_sharing.additive<i32>
}

// -----

mpc.kernel @yield_wrong_count(%a: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  // expected-error@+1 {{'mpc.yield' op yields values of types ('!secret_sharing.additive<i32>', '!secret_sharing.additive<i32>'), but the enclosing kernel '@yield_wrong_count' returns ('!secret_sharing.additive<i32>')}}
  mpc.yield %a, %a : !secret_sharing.additive<i32>, !secret_sharing.additive<i32>
}

// -----

// The terminator may only be left out of a kernel with no results.
// expected-error@+1 {{'mpc.yield' op yields values of types (), but the enclosing kernel '@yield_left_out' returns ('!secret_sharing.additive<i32>')}}
mpc.kernel @yield_left_out(%a: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
}

// -----

func.func @yield_outside_kernel() {
  // expected-error@+1 {{'mpc.yield' op expects parent op 'mpc.kernel'}}
  mpc.yield
}

// -----

func.func @kernel_inside_function() {
  // expected-error@+1 {{'mpc.kernel' op expects parent op 'builtin.module'}}
  mpc.kernel @nested() {
  }
  return
}

// -----

// expected-error@+1 {{'mpc.kernel' op has block arguments of types ('i64'), but its type declares arguments of types ('i32')}}
"mpc.kernel"() <{function_type = (i32) -> (), sym_name = "block_argument_type"}> ({
^bb0(%a: i64):
  "mpc.yield"() : () -> ()
}) : () -> ()

// -----

// expected-error@+1 {{'mpc.kernel' op has block arguments of types (), but its type declares arguments of types ('i32')}}
"mpc.kernel"() <{function_type = (i32) -> (), sym_name = "block_argument_count"}> ({
  "mpc.yield"() : () -> ()
}) : () -> ()

// -----

//===----------------------------------------------------------------------===//
// The mpc.kernel attribute
//===----------------------------------------------------------------------===//

mpc.kernel @mul_shared(%lhs: !secret_sharing.additive<i32>, %rhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %lhs, %rhs : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @pin_is_a_plain_symbol_reference(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.muli' op expects the 'mpc.kernel' attribute to be of the form #mpc.kernel<@kernel_name>, but found @mul_shared}}
  %0 = arith.muli %a, %b {mpc.kernel = @mul_shared} : i32
  return %0 : i32
}

// -----

func.func @pin_to_missing_kernel(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.muli' op is pinned to '@missing', which does not name an mpc.kernel in the enclosing module}}
  %0 = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@missing>} : i32
  return %0 : i32
}

// -----

func.func @pin_to_function(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.muli' op is pinned to '@pin_to_function', which does not name an mpc.kernel in the enclosing module}}
  %0 = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@pin_to_function>} : i32
  return %0 : i32
}

// -----

// expected-note@+1 {{kernel defined here}}
mpc.kernel @mul_shared(%lhs: !secret_sharing.additive<i32>, %rhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %lhs, %rhs : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @pin_operand_count(%condition: i1, %a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.select' op has 3 operand(s) and 1 result(s), but is pinned to kernel '@mul_shared' of type '(!secret_sharing.additive<i32>, !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32>'}}
  %0 = arith.select %condition, %a, %b {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  return %0 : i32
}

// -----

// expected-note@+1 {{kernel defined here}}
mpc.kernel @mul_shared(%lhs: !secret_sharing.additive<i32>, %rhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %lhs, %rhs : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @pin_operand_type(%a: i16, %b: i16) -> i16 {
  // expected-error@+1 {{'arith.muli' op has operand #0 of type 'i16', but kernel '@mul_shared' takes its argument #0 as '!secret_sharing.additive<i32>', which is neither that type nor an MPC type representing it}}
  %0 = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@mul_shared>} : i16
  return %0 : i16
}

// -----

// expected-note@+1 {{kernel defined here}}
mpc.kernel @mul_shared(%lhs: !secret_sharing.additive<i32>, %rhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %lhs, %rhs : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @pin_result_type(%a: i32, %b: i32) -> i1 {
  // expected-error@+1 {{'arith.cmpi' op has result #0 of type 'i1', but kernel '@mul_shared' returns its result #0 as '!secret_sharing.additive<i32>', which is neither that type nor an MPC type representing it}}
  %0 = arith.cmpi ult, %a, %b {mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  return %0 : i1
}

// -----

//===----------------------------------------------------------------------===//
// mpc.convert_scheme, mpc.scheme, and mpc.kernel_candidates
//===----------------------------------------------------------------------===//

func.func @convert_scheme_on_mpc_type(%x: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  // expected-error@+1 {{'mpc.convert_scheme' op operates on non-MPC types, but got '!secret_sharing.additive<i32>'}}
  %0 = mpc.convert_scheme %x : !secret_sharing.additive<i32> from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  return %0 : !secret_sharing.additive<i32>
}

// -----

func.func @empty_scheme_name(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{mpc.scheme name must not be empty}}
  %0 = arith.addi %a, %b {mpc.scheme = #mpc.scheme<"">} : i32
  return %0 : i32
}

// -----

func.func @empty_kernel_candidates(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{mpc.kernel_candidates requires at least one candidate kernel}}
  %0 = arith.addi %a, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[]>} : i32
  return %0 : i32
}

// -----

mpc.kernel @mul_shared(%lhs: !secret_sharing.additive<i32>, %rhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %lhs, %rhs : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @duplicate_kernel_candidates(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{duplicate candidate kernel '@mul_shared' in mpc.kernel_candidates}}
  %0 = arith.muli %a, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[@mul_shared, @mul_shared]>} : i32
  return %0 : i32
}

// -----

func.func @missing_candidate_kernel(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.muli' op lists candidate '@missing', which does not name an mpc.kernel in the enclosing module}}
  %0 = arith.muli %a, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[@missing]>} : i32
  return %0 : i32
}

// -----

mpc.kernel @mul_shared(%lhs: !secret_sharing.additive<i32>, %rhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %lhs, %rhs : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @conflicting_scheme_and_kernel(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.muli' op cannot have both 'mpc.scheme' and 'mpc.kernel' attributes}}
  %0 = arith.muli %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">, mpc.kernel = #mpc.kernel<@mul_shared>} : i32
  return %0 : i32
}

// -----

mpc.kernel @mul_shared(%lhs: !secret_sharing.additive<i32>, %rhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  %0 = secret_sharing.mul %lhs, %rhs : !secret_sharing.additive<i32>
  mpc.yield %0 : !secret_sharing.additive<i32>
}

func.func @conflicting_kernel_and_candidates(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.muli' op cannot have both 'mpc.kernel' and 'mpc.kernel_candidates' attributes}}
  %0 = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@mul_shared>, mpc.kernel_candidates = #mpc.kernel_candidates<[@mul_shared]>} : i32
  return %0 : i32
}

// -----

func.func @bad_scheme_attr_type(%a: i32, %b: i32) -> i32 {
  // expected-error@+1 {{'arith.addi' op expects the 'mpc.scheme' attribute to be of the form #mpc.scheme<"...">, but found "secret_sharing"}}
  %0 = arith.addi %a, %b {mpc.scheme = "secret_sharing"} : i32
  return %0 : i32
}

// -----

// expected-error@+1 {{'func.func' op expects the 'mpc.scheme' argument attribute to be of the form #mpc.scheme<"...">, but found "secret_sharing"}}
func.func @bad_arg_scheme_attr(%a: i32 {mpc.scheme = "secret_sharing"}) -> i32 {
  return %a : i32
}

// -----

// expected-error@+1 {{'func.func' op expects the 'mpc.scheme' result attribute to be of the form #mpc.scheme<"...">, but found "secret_sharing"}}
func.func @bad_result_scheme_attr(%a: i32) -> (i32 {mpc.scheme = "secret_sharing"}) {
  return %a : i32
}

// -----

// expected-error@+1 {{'mpc.kernel' op target_op must not be empty}}
mpc.kernel @empty_target(%lhs: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> for "" {
  mpc.yield %lhs : !secret_sharing.additive<i32>
}

// -----

//===----------------------------------------------------------------------===//
// mpc.party, mpc.assign_scheme, mpc.input, mpc.from_public, mpc.reveal
//===----------------------------------------------------------------------===//

// expected-error@+1 {{mpc.party name must not be empty}}
func.func @empty_party_name(%a: i32 {mpc.party = #mpc.party<"">}) -> i32 {
  return %a : i32
}

// -----

// expected-error@+1 {{'func.func' op does not allow 'mpc.party' = #mpc.party<"all"> on an input argument (omit the attribute for public inputs)}}
func.func @all_party_on_arg(%a: i32 {mpc.party = #mpc.party<"all">}) -> i32 {
  return %a : i32
}

// -----

// expected-error@+1 {{'func.func' op expects the 'mpc.party' argument attribute to be of the form #mpc.party<"...">, but found "server"}}
func.func @bad_arg_party_attr(%a: i32 {mpc.party = "server"}) -> i32 {
  return %a : i32
}

// -----

// expected-error@+1 {{'func.func' op expects the 'mpc.party' result attribute to be of the form #mpc.party<"...">, but found "all"}}
func.func @bad_result_party_attr(%a: i32) -> (i32 {mpc.party = "all"}) {
  return %a : i32
}

// -----

func.func @assign_scheme_on_mpc_type(%x: !secret_sharing.additive<i32>) -> !secret_sharing.additive<i32> {
  // expected-error@+1 {{'mpc.assign_scheme' op operates on non-MPC types, but got '!secret_sharing.additive<i32>'}}
  %0 = mpc.assign_scheme %x : !secret_sharing.additive<i32> to #mpc.scheme<"secret_sharing">
  return %0 : !secret_sharing.additive<i32>
}

// -----

func.func @input_from_all(%x: i32) -> !secret_sharing.additive<i32> {
  // expected-error@+1 {{'mpc.input' op party must name a single owning party, not '"all"' (use 'mpc.from_public' for public values)}}
  %0 = mpc.input %x : i32 -> !secret_sharing.additive<i32> from #mpc.party<"all">
  return %0 : !secret_sharing.additive<i32>
}

// -----

func.func @input_type_mismatch(%x: i16) -> !secret_sharing.additive<i32> {
  // expected-error@+1 {{'mpc.input' op requires output cleartext type 'i32' to match input type 'i16'}}
  %0 = mpc.input %x : i16 -> !secret_sharing.additive<i32> from #mpc.party<"server">
  return %0 : !secret_sharing.additive<i32>
}

// -----

func.func @from_public_type_mismatch(%x: i16) -> !garbled_circuit.wires<i32> {
  // expected-error@+1 {{'mpc.from_public' op requires output cleartext type 'i32' to match input type 'i16'}}
  %0 = mpc.from_public %x : i16 -> !garbled_circuit.wires<i32>
  return %0 : !garbled_circuit.wires<i32>
}

// -----

func.func @reveal_type_mismatch(%x: !garbled_circuit.wires<i32>) -> i16 {
  // expected-error@+1 {{'mpc.reveal' op requires output type 'i16' to match input cleartext type 'i32'}}
  %0 = mpc.reveal %x : !garbled_circuit.wires<i32> -> i16 to #mpc.party<"all">
  return %0 : i16
}

// -----

func.func @tensor_convert_shape_mismatch(%x: tensor<2x4x!secret_sharing.additive<i32>>) -> tensor<4x2x!garbled_circuit.wires<i32>> {
  // expected-error@+1 {{'mpc.convert' op requires input and output to represent the same cleartext type}}
  %0 = mpc.convert %x : tensor<2x4x!secret_sharing.additive<i32>> to tensor<4x2x!garbled_circuit.wires<i32>>
  return %0 : tensor<4x2x!garbled_circuit.wires<i32>>
}

// -----

func.func @tensor_input_shape_mismatch(%x: tensor<2x4xi32>) -> tensor<8x!secret_sharing.additive<i32>> {
  // expected-error@+1 {{'mpc.input' op requires output cleartext type 'tensor<8xi32>' to match input type 'tensor<2x4xi32>'}}
  %0 = mpc.input %x : tensor<2x4xi32> -> tensor<8x!secret_sharing.additive<i32>> from #mpc.party<"server">
  return %0 : tensor<8x!secret_sharing.additive<i32>>
}

// -----

func.func @tensor_assign_scheme_on_mpc(%x: tensor<4x!secret_sharing.additive<i32>>) -> tensor<4x!secret_sharing.additive<i32>> {
  // expected-error@+1 {{'mpc.assign_scheme' op operates on non-MPC types}}
  %0 = mpc.assign_scheme %x : tensor<4x!secret_sharing.additive<i32>> to #mpc.scheme<"secret_sharing">
  return %0 : tensor<4x!secret_sharing.additive<i32>>
}
