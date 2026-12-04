// RUN: heir-opt --mpc-partition --verify-diagnostics --split-input-file %s

// expected-error@+1 {{secret argument #0 has type 'tensor<?x4xi32>', but MPC partitioning currently supports only signless integer scalars and statically shaped ranked tensors thereof}}
func.func @dynamic_tensor_arg(%a: tensor<?x4xi32> {secret.secret}) -> tensor<?x4xi32> {
  return %a : tensor<?x4xi32>
}

// -----

// expected-error@+1 {{secret argument #1 has type 'index', but MPC partitioning currently supports only signless integer scalars and statically shaped ranked tensors thereof}}
func.func @secret_index_in_tensor_extract(
    %t: tensor<4xi32> {secret.secret},
    %idx: index {secret.secret}) -> i32 {
  %v = tensor.extract %t[%idx] : tensor<4xi32>
  return %v : i32
}

// -----

func.func @secret_derived_index_in_tensor_extract(
    %t: tensor<4xi32> {secret.secret},
    %k: i32 {secret.secret}) -> i32 {
  // expected-error@+1 {{unsupported secret operation in MPC partitioning}}
  %idx = arith.index_cast %k : i32 to index
  %v = tensor.extract %t[%idx] : tensor<4xi32>
  return %v : i32
}

// -----

func.func @dynamic_slice_result(
    %t: tensor<8xi32> {secret.secret},
    %sz: index) -> tensor<?xi32> {
  // expected-error@+1 {{result #0 (secret_sharing) has unsupported type 'tensor<?xi32>'}}
  %s = tensor.extract_slice %t[0] [%sz] [1] : tensor<8xi32> to tensor<?xi32>
  return %s : tensor<?xi32>
}

// -----

func.func @non_constant_shrsi(
    %x: tensor<4xi32> {secret.secret},
    %shift: tensor<4xi32> {secret.secret}) -> tensor<4xi32> {
  // expected-error@+1 {{unsupported secret operation in MPC partitioning}}
  %r = arith.shrsi %x, %shift : tensor<4xi32>
  return %r : tensor<4xi32>
}

// -----

func.func @out_of_range_constant_shrsi(
    %x: tensor<4xi32> {secret.secret}) -> tensor<4xi32> {
  %c32 = arith.constant dense<32> : tensor<4xi32>
  // expected-error@+1 {{unpinned op mixes secret and public operands (operand #1 is not secret)}}
  %r = arith.shrsi %x, %c32 : tensor<4xi32>
  return %r : tensor<4xi32>
}

// -----

func.func @maxsi_pinned_to_secret_sharing(
    %x: tensor<4xi32> {secret.secret},
    %y: tensor<4xi32> {secret.secret}) -> tensor<4xi32> {
  // expected-error@+1 {{cannot be implemented with built-in scheme 'secret_sharing'}}
  %m = arith.maxsi %x, %y {mpc.scheme = #mpc.scheme<"secret_sharing">} : tensor<4xi32>
  return %m : tensor<4xi32>
}

// -----

// expected-error@+1 {{secret argument #0 has type 'tensor<1x1x4x4xf32>', but MPC partitioning currently supports only signless integer scalars and statically shaped ranked tensors thereof}}
func.func @linalg_conv_with_float_element_type(
    %x: tensor<1x1x4x4xf32> {secret.secret}) -> tensor<1x1x4x4xf32> {
  return %x : tensor<1x1x4x4xf32>
}
