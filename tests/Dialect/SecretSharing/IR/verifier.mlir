// RUN: heir-opt --verify-diagnostics --split-input-file %s

// expected-error@+1 {{expected the cleartext type of an additive secret sharing to be a signless integer type, but found 'f32'}}
func.func @float_cleartext_type(%x: !secret_sharing.additive<f32>) {
  return
}

// -----

// expected-error@+1 {{expected the cleartext type of an additive secret sharing to be a signless integer type, but found 'si32'}}
func.func @signed_cleartext_type(%x: !secret_sharing.additive<si32>) {
  return
}

// -----

func.func @operand_not_shared(%x: i32) {
  // expected-error@+1 {{'secret_sharing.add' op operand #0 must be additively secret-shared integer or ranked tensor of additively secret-shared integer values, but got 'i32'}}
  %0 = secret_sharing.add %x, %x : i32
  return
}

// -----

func.func @mismatched_widths(%x: !secret_sharing.additive<i32>, %y: !secret_sharing.additive<i16>) {
  // expected-error@+1 {{'secret_sharing.mul' op requires the same type for all operands and results}}
  %0 = "secret_sharing.mul"(%x, %y) : (!secret_sharing.additive<i32>, !secret_sharing.additive<i16>) -> !secret_sharing.additive<i32>
  return
}

// -----

func.func @mismatched_tensor_shapes(%x: tensor<2x4x!secret_sharing.additive<i32>>, %y: tensor<4x2x!secret_sharing.additive<i32>>) {
  // expected-error@+1 {{'secret_sharing.add' op requires the same type for all operands and results}}
  %0 = "secret_sharing.add"(%x, %y) : (tensor<2x4x!secret_sharing.additive<i32>>, tensor<4x2x!secret_sharing.additive<i32>>) -> tensor<2x4x!secret_sharing.additive<i32>>
  return
}
