// RUN: heir-opt --verify-diagnostics --split-input-file %s

// expected-error@+1 {{expected the cleartext type of garbled wires to be a signless integer type, but found 'tensor<4xi32>'}}
func.func @tensor_cleartext_type(%x: !garbled_circuit.wires<tensor<4xi32>>) {
  return
}

// -----

func.func @operand_not_garbled(%x: i32) {
  // expected-error@+1 {{'garbled_circuit.add' op operand #0 must be integer carried on garbled wires or ranked tensor of integer carried on garbled wires values, but got 'i32'}}
  %0 = garbled_circuit.add %x, %x : i32
  return
}

// -----

func.func @cmp_mismatched_operands(%x: !garbled_circuit.wires<i32>, %y: !garbled_circuit.wires<i16>) {
  // expected-error@+1 {{'garbled_circuit.cmp' op requires all operands to have the same type}}
  %0 = "garbled_circuit.cmp"(%x, %y) <{predicate = 6 : i64}> : (!garbled_circuit.wires<i32>, !garbled_circuit.wires<i16>) -> !garbled_circuit.wires<i1>
  return
}

// -----

func.func @cmp_result_not_a_bit(%x: !garbled_circuit.wires<i32>) {
  // expected-error@+1 {{'garbled_circuit.cmp' op failed to verify that output is a single garbled bit}}
  %0 = "garbled_circuit.cmp"(%x, %x) <{predicate = 6 : i64}> : (!garbled_circuit.wires<i32>, !garbled_circuit.wires<i32>) -> !garbled_circuit.wires<i32>
  return
}

// -----

func.func @select_condition_not_a_bit(%x: !garbled_circuit.wires<i32>) {
  // expected-error@+1 {{'garbled_circuit.select' op failed to verify that condition is a single garbled bit}}
  %0 = "garbled_circuit.select"(%x, %x, %x) : (!garbled_circuit.wires<i32>, !garbled_circuit.wires<i32>, !garbled_circuit.wires<i32>) -> !garbled_circuit.wires<i32>
  return
}

// -----

func.func @select_mismatched_values(%condition: !garbled_circuit.wires<i1>, %x: !garbled_circuit.wires<i32>, %y: !garbled_circuit.wires<i16>) {
  // expected-error@+1 {{'garbled_circuit.select' op failed to verify that all of {trueValue, falseValue, output} have same type}}
  %0 = "garbled_circuit.select"(%condition, %x, %y) : (!garbled_circuit.wires<i1>, !garbled_circuit.wires<i32>, !garbled_circuit.wires<i16>) -> !garbled_circuit.wires<i32>
  return
}

// -----

func.func @shrsi_negative_shift(%x: !garbled_circuit.wires<i32>) {
  // expected-error@+1 {{shift amount -1 must satisfy 0 <= shift < 32}}
  %0 = garbled_circuit.shrsi %x, -1 : !garbled_circuit.wires<i32>
  return
}

// -----

func.func @shrsi_out_of_range_shift(%x: tensor<4x!garbled_circuit.wires<i16>>) {
  // expected-error@+1 {{shift amount 16 must satisfy 0 <= shift < 16}}
  %0 = garbled_circuit.shrsi %x, 16 : tensor<4x!garbled_circuit.wires<i16>>
  return
}

// -----

func.func @tensor_cmp_mismatched_shape(%x: tensor<2x4x!garbled_circuit.wires<i32>>) {
  // expected-error@+1 {{'garbled_circuit.cmp' op failed to verify that output is a single garbled bit}}
  %0 = "garbled_circuit.cmp"(%x, %x) <{predicate = 6 : i64}> : (tensor<2x4x!garbled_circuit.wires<i32>>, tensor<2x4x!garbled_circuit.wires<i32>>) -> tensor<4x2x!garbled_circuit.wires<i1>>
  return
}

// -----

func.func @tensor_select_mismatched_condition_shape(%c: tensor<4x2x!garbled_circuit.wires<i1>>, %x: tensor<2x4x!garbled_circuit.wires<i32>>) {
  // expected-error@+1 {{'garbled_circuit.select' op failed to verify that condition is a single garbled bit}}
  %0 = "garbled_circuit.select"(%c, %x, %x) : (tensor<4x2x!garbled_circuit.wires<i1>>, tensor<2x4x!garbled_circuit.wires<i32>>, tensor<2x4x!garbled_circuit.wires<i32>>) -> tensor<2x4x!garbled_circuit.wires<i32>>
  return
}
