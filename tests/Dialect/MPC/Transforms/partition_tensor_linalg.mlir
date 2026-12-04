// RUN: heir-opt --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-implement-kernels %s | FileCheck %s
// RUN: heir-opt --mpc-partition --mpc-implement-kernels --mpc-implement-kernels %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

mpc.kernel @custom_matmul_gc(
    %lhs: tensor<1x4x!wires>,
    %rhs: tensor<4x2x!wires>,
    %init: tensor<1x2x!wires>) -> tensor<1x2x!wires> {
  %0 = linalg.generic {
      indexing_maps = [
        affine_map<(d0, d1, d2) -> (d0, d2)>,
        affine_map<(d0, d1, d2) -> (d2, d1)>,
        affine_map<(d0, d1, d2) -> (d0, d1)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%lhs, %rhs : tensor<1x4x!wires>, tensor<4x2x!wires>)
      outs(%init : tensor<1x2x!wires>) {
  ^bb0(%a: !wires, %b: !wires, %acc: !wires):
    %p = garbled_circuit.mul %a, %b : !wires
    %s = garbled_circuit.add %acc, %p : !wires
    linalg.yield %s : !wires
  } -> tensor<1x2x!wires>
  mpc.yield %0 : tensor<1x2x!wires>
}

// Elementwise tensor arithmetic: muli/addi stay in secret sharing, then a
// single A->Y tensor conversion feeds shrsi + maxsi in garbled circuits.
// ANNOT: func.func @elementwise_tensor_arith(
// ANNOT: arith.muli %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"secret_sharing">} : tensor<2x4xi32>
// ANNOT: mpc.convert_scheme %{{.*}} : tensor<2x4xi32> from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT: arith.shrsi %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"garbled_circuit">} : tensor<2x4xi32>
// ANNOT: arith.maxsi %{{.*}}, %{{.*}} {mpc.scheme = #mpc.scheme<"garbled_circuit">} : tensor<2x4xi32>
// CHECK: func.func @elementwise_tensor_arith(%[[x:.*]]: tensor<2x4xi32>, %[[y:.*]]: tensor<2x4xi32>) -> tensor<2x4xi32>
// CHECK-DAG: %[[in_x:.*]] = mpc.input %[[x]] : tensor<2x4xi32> -> tensor<2x4x!additive_i32> from #mpc.party<"client">
// CHECK-DAG: %[[in_y:.*]] = mpc.input %[[y]] : tensor<2x4xi32> -> tensor<2x4x!additive_i32> from #mpc.party<"server">
// CHECK: %[[prod:.*]] = secret_sharing.mul %[[in_x]], %[[in_y]] : tensor<2x4x!additive_i32>
// CHECK: %[[sum:.*]] = secret_sharing.add %[[prod]], %[[in_x]] : tensor<2x4x!additive_i32>
// CHECK: %[[w:.*]] = mpc.convert %[[sum]] : tensor<2x4x!additive_i32> to tensor<2x4x!wires_i32>
// CHECK: %[[sh:.*]] = garbled_circuit.shrsi %[[w]], 4 : tensor<2x4x!wires_i32>
// CHECK: %[[cmp:.*]] = garbled_circuit.cmp sgt, %[[sh]], %{{.*}} : tensor<2x4x!wires_i32>
// CHECK: %[[sel:.*]] = garbled_circuit.select %[[cmp]], %[[sh]], %{{.*}} : tensor<2x4x!wires_i32>
// CHECK: %[[rev:.*]] = mpc.reveal %[[sel]] : tensor<2x4x!wires_i32> -> tensor<2x4xi32> to #mpc.party<"all">
// CHECK: return %[[rev]] : tensor<2x4xi32>
func.func @elementwise_tensor_arith(
    %x: tensor<2x4xi32> {mpc.party = #mpc.party<"client">},
    %y: tensor<2x4xi32> {mpc.party = #mpc.party<"server">})
    -> (tensor<2x4xi32> {mpc.party = #mpc.party<"all">}) {
  %c4 = arith.constant dense<4> : tensor<2x4xi32>
  %c0 = arith.constant dense<0> : tensor<2x4xi32>
  %prod = arith.muli %x, %y : tensor<2x4xi32>
  %sum = arith.addi %prod, %x : tensor<2x4xi32>
  %sh = arith.shrsi %sum, %c4 : tensor<2x4xi32>
  %relu = arith.maxsi %sh, %c0 : tensor<2x4xi32>
  return %relu : tensor<2x4xi32>
}

// Structural tensor operations (pad, extract_slice, insert_slice,
// collapse_shape, expand_shape, extract, insert, splat, from_elements) stay
// in secret sharing with zero conversions.
// ANNOT: func.func @structural_tensor_ops(
// ANNOT-NOT: mpc.convert_scheme
// CHECK: func.func @structural_tensor_ops(%[[x:.*]]: tensor<2x2x!additive_i32>, %[[s:.*]]: !additive_i32) -> tensor<4x4x!additive_i32>
// CHECK-NOT: mpc.convert
// CHECK: tensor.pad %[[x]] low[1, 1] high[1, 1]
// CHECK: tensor.yield %{{.*}} : !additive_i32
// CHECK: tensor.extract_slice %{{.*}}[1, 1] [2, 2] [1, 1] : tensor<4x4x!additive_i32> to tensor<2x2x!additive_i32>
// CHECK: tensor.collapse_shape %{{.*}} {{\[}}[0, 1]{{\]}} : tensor<2x2x!additive_i32> into tensor<4x!additive_i32>
// CHECK: tensor.extract %{{.*}}[%{{.*}}] : tensor<4x!additive_i32>
// CHECK: secret_sharing.mul %{{.*}}, %[[s]] : !additive_i32
// CHECK: tensor.insert %{{.*}} into %{{.*}}[%{{.*}}] : tensor<4x!additive_i32>
// CHECK: tensor.expand_shape %{{.*}} {{\[}}[0, 1]{{\]}} output_shape [2, 2] : tensor<4x!additive_i32> into tensor<2x2x!additive_i32>
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0] [2, 2] [1, 1] : tensor<2x2x!additive_i32> into tensor<4x4x!additive_i32>
// CHECK: tensor.splat %[[s]] : tensor<2x2x!additive_i32>
// CHECK: tensor.from_elements %[[s]], %[[s]] : tensor<2x!additive_i32>
func.func @structural_tensor_ops(
    %x: tensor<2x2xi32> {secret.secret},
    %s: i32 {secret.secret}) -> tensor<4x4xi32> {
  %c0 = arith.constant 0 : i32
  %i0 = arith.constant 0 : index
  %padded = tensor.pad %x low[1, 1] high[1, 1] {
  ^bb0(%d0: index, %d1: index):
    tensor.yield %c0 : i32
  } : tensor<2x2xi32> to tensor<4x4xi32>
  %slice = tensor.extract_slice %padded[1, 1] [2, 2] [1, 1]
      : tensor<4x4xi32> to tensor<2x2xi32>
  %flat = tensor.collapse_shape %slice [[0, 1]]
      : tensor<2x2xi32> into tensor<4xi32>
  %elem = tensor.extract %flat[%i0] : tensor<4xi32>
  %scaled = arith.muli %elem, %s : i32
  %upd = tensor.insert %scaled into %flat[%i0] : tensor<4xi32>
  %restored = tensor.expand_shape %upd [[0, 1]] output_shape [2, 2]
      : tensor<4xi32> into tensor<2x2xi32>
  %inserted = tensor.insert_slice %restored into %padded[0, 0] [2, 2] [1, 1]
      : tensor<2x2xi32> into tensor<4x4xi32>
  %sp = tensor.splat %s : tensor<2x2xi32>
  %fe = tensor.from_elements %s, %s : tensor<2xi32>
  %fe0 = tensor.extract %fe[%i0] : tensor<2xi32>
  %sp0 = tensor.extract %sp[%i0, %i0] : tensor<2x2xi32>
  %mix = arith.addi %fe0, %sp0 : i32
  %final = tensor.insert %mix into %inserted[%i0, %i0] : tensor<4x4xi32>
  return %final : tensor<4x4xi32>
}

// Mini CNN block (public weights): conv2d stays in secret sharing, fused
// shift+ReLU, avgpool sum, and avgpool shift stay together in garbled circuits
// (avoiding a Y->A->Y round trip), and final FC matmul runs in secret sharing.
// ANNOT: func.func @conv_relu_pool_fc_public_weights(
// ANNOT: linalg.conv_2d_nchw_fchw {mpc.scheme = #mpc.scheme<"secret_sharing">, dilations = {{.*}}, strides = {{.*}}}
// ANNOT: mpc.convert_scheme %{{.*}} : tensor<1x2x4x4xi32> from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
// ANNOT: linalg.generic {{.*}} attrs = {mpc.scheme = #mpc.scheme<"garbled_circuit">}
// ANNOT: linalg.pooling_nchw_sum {mpc.scheme = #mpc.scheme<"garbled_circuit">,
// ANNOT: linalg.matmul {mpc.scheme = #mpc.scheme<"secret_sharing">}
// CHECK: func.func @conv_relu_pool_fc_public_weights(%[[img:.*]]: tensor<1x1x6x6x!additive_i32>) -> tensor<1x3x!additive_i32>
// CHECK: linalg.generic
// CHECK: secret_sharing.mul
// CHECK: secret_sharing.add
// CHECK: mpc.convert %{{.*}} : tensor<1x2x4x4x!additive_i32> to tensor<1x2x4x4x!wires_i32>
// CHECK: linalg.generic
// CHECK: garbled_circuit.shrsi %{{.*}}, 8 : !wires_i32
// CHECK: garbled_circuit.cmp sgt
// CHECK: garbled_circuit.select
// CHECK: tensor.collapse_shape
// CHECK: linalg.generic
// CHECK: secret_sharing.mul
// CHECK: secret_sharing.add
// CHECK: return %{{.*}} : tensor<1x3x!additive_i32>
func.func @conv_relu_pool_fc_public_weights(
    %img: tensor<1x1x6x6xi32> {secret.secret}) -> tensor<1x3xi32> {
  %c0 = arith.constant 0 : i32
  %c2 = arith.constant 2 : i32
  %c8 = arith.constant 8 : i32
  %w_conv = arith.constant dense<1> : tensor<2x1x3x3xi32>
  %b_conv = arith.constant dense<3> : tensor<2xi32>
  %w_fc = arith.constant dense<1> : tensor<3x8xi32>

  %e_conv = tensor.empty() : tensor<1x2x4x4xi32>
  %bias_bc = linalg.broadcast ins(%b_conv : tensor<2xi32>)
      outs(%e_conv : tensor<1x2x4x4xi32>) dimensions = [0, 2, 3]
  %conv = linalg.conv_2d_nchw_fchw
      {dilations = dense<1> : vector<2xi64>,
       strides = dense<1> : vector<2xi64>}
      ins(%img, %w_conv : tensor<1x1x6x6xi32>, tensor<2x1x3x3xi32>)
      outs(%bias_bc : tensor<1x2x4x4xi32>) -> tensor<1x2x4x4xi32>

  // Reuse %e_conv as an unused DPS init; lowering must materialize a fresh
  // MPC-typed tensor.empty without colliding with the public broadcast init.
  %relu = linalg.generic {
      indexing_maps = [#id4, #id4],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%conv : tensor<1x2x4x4xi32>)
      outs(%e_conv : tensor<1x2x4x4xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %pos = arith.cmpi sgt, %sh, %c0 : i32
    %r = arith.select %pos, %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x2x4x4xi32>

  %win = tensor.empty() : tensor<2x2xi32>
  %e_pool = tensor.empty() : tensor<1x2x2x2xi32>
  %z_pool = linalg.fill ins(%c0 : i32) outs(%e_pool : tensor<1x2x2x2xi32>)
      -> tensor<1x2x2x2xi32>
  %pool = linalg.pooling_nchw_sum
      {dilations = dense<1> : vector<2xi64>,
       strides = dense<2> : vector<2xi64>}
      ins(%relu, %win : tensor<1x2x4x4xi32>, tensor<2x2xi32>)
      outs(%z_pool : tensor<1x2x2x2xi32>) -> tensor<1x2x2x2xi32>
  %avg = linalg.generic {
      indexing_maps = [#id4, #id4],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%pool : tensor<1x2x2x2xi32>)
      outs(%e_pool : tensor<1x2x2x2xi32>) {
  ^bb0(%in: i32, %out: i32):
    %q = arith.shrsi %in, %c2 : i32
    linalg.yield %q : i32
  } -> tensor<1x2x2x2xi32>

  %flat = tensor.collapse_shape %avg [[0], [1, 2, 3]]
      : tensor<1x2x2x2xi32> into tensor<1x8xi32>
  %e_wt = tensor.empty() : tensor<8x3xi32>
  %wt = linalg.transpose ins(%w_fc : tensor<3x8xi32>)
      outs(%e_wt : tensor<8x3xi32>) permutation = [1, 0]
  %e_fc = tensor.empty() : tensor<1x3xi32>
  %z_fc = linalg.fill ins(%c0 : i32) outs(%e_fc : tensor<1x3xi32>)
      -> tensor<1x3xi32>
  %logits = linalg.matmul
      ins(%flat, %wt : tensor<1x8xi32>, tensor<8x3xi32>)
      outs(%z_fc : tensor<1x3xi32>) -> tensor<1x3xi32>
  return %logits : tensor<1x3xi32>
}

// Private server weights with max-pooling: conv runs in secret sharing,
// maxpool runs in garbled circuits.
// CHECK: func.func @conv_private_weights_and_maxpool(%[[img:.*]]: tensor<1x1x6x6x!additive_i32>, %[[w:.*]]: tensor<2x1x3x3x!additive_i32>) -> tensor<1x2x2x2x!wires_i32>
// CHECK: linalg.generic
// CHECK: secret_sharing.mul
// CHECK: secret_sharing.add
// CHECK: mpc.convert %{{.*}} : tensor<1x2x4x4x!additive_i32> to tensor<1x2x4x4x!wires_i32>
// CHECK: linalg.generic
// CHECK: garbled_circuit.cmp sgt
// CHECK: garbled_circuit.select
// CHECK: return %{{.*}} : tensor<1x2x2x2x!wires_i32>
func.func @conv_private_weights_and_maxpool(
    %img: tensor<1x1x6x6xi32> {secret.secret},
    %w: tensor<2x1x3x3xi32> {secret.secret}) -> tensor<1x2x2x2xi32> {
  %c0 = arith.constant 0 : i32
  %cmin = arith.constant -2147483648 : i32
  %e_conv = tensor.empty() : tensor<1x2x4x4xi32>
  %z_conv = linalg.fill ins(%c0 : i32) outs(%e_conv : tensor<1x2x4x4xi32>)
      -> tensor<1x2x4x4xi32>
  %conv = linalg.conv_2d_nchw_fchw
      {dilations = dense<1> : vector<2xi64>,
       strides = dense<1> : vector<2xi64>}
      ins(%img, %w : tensor<1x1x6x6xi32>, tensor<2x1x3x3xi32>)
      outs(%z_conv : tensor<1x2x4x4xi32>) -> tensor<1x2x4x4xi32>
  %win = tensor.empty() : tensor<2x2xi32>
  %e_pool = tensor.empty() : tensor<1x2x2x2xi32>
  %init_pool = linalg.fill ins(%cmin : i32) outs(%e_pool : tensor<1x2x2x2xi32>)
      -> tensor<1x2x2x2xi32>
  %maxp = linalg.pooling_nchw_max
      {dilations = dense<1> : vector<2xi64>,
       strides = dense<2> : vector<2xi64>}
      ins(%conv, %win : tensor<1x2x4x4xi32>, tensor<2x2xi32>)
      outs(%init_pool : tensor<1x2x2x2xi32>) -> tensor<1x2x2x2xi32>
  return %maxp : tensor<1x2x2x2xi32>
}

// Implicitly captured secret scalar inside a linalg.generic body is tracked,
// assigned a compatible scheme, and converted cleanly if needed.
// CHECK: func.func @linalg_generic_captured_secret(%[[x:.*]]: tensor<2x4x!additive_i32>, %[[y:.*]]: tensor<2x4x!additive_i32>, %[[thresh:.*]]: !wires_i32) -> tensor<2x4x!wires_i32>
// CHECK: %[[p:.*]] = secret_sharing.mul %[[x]], %[[y]] : tensor<2x4x!additive_i32>
// CHECK: %[[pw:.*]] = mpc.convert %[[p]] : tensor<2x4x!additive_i32> to tensor<2x4x!wires_i32>
// CHECK: linalg.generic
// CHECK: garbled_circuit.cmp sgt, %{{.*}}, %[[thresh]] : !wires_i32
// CHECK: garbled_circuit.select %{{.*}}, %{{.*}}, %[[thresh]] : !wires_i32
func.func @linalg_generic_captured_secret(
    %x: tensor<2x4xi32> {secret.secret},
    %y: tensor<2x4xi32> {secret.secret},
    %thresh: i32 {secret.secret}) -> tensor<2x4xi32> {
  %p = arith.muli %x, %y : tensor<2x4xi32>
  %e = tensor.empty() : tensor<2x4xi32>
  %r = linalg.generic {
      indexing_maps = [#id2, #id2],
      iterator_types = ["parallel", "parallel"]}
      ins(%p : tensor<2x4xi32>)
      outs(%e : tensor<2x4xi32>) {
  ^bb0(%in: i32, %out: i32):
    %gt = arith.cmpi sgt, %in, %thresh : i32
    %sel = arith.select %gt, %in, %thresh : i32
    linalg.yield %sel : i32
  } -> tensor<2x4xi32>
  return %r : tensor<2x4xi32>
}

// Secret tensors carried across `scf.for` and wrapped in `secret.generic`.
// CHECK: func.func @secret_tensor_loop_and_generic(%[[x:.*]]: tensor<4x!additive_i32>, %[[y:.*]]: tensor<4x!wires_i32>) -> tensor<4x!wires_i32>
// CHECK-NOT: secret.generic
// CHECK: %[[loop:.*]] = scf.for {{.*}} iter_args(%[[acc:.*]] = %[[x]]) -> (tensor<4x!additive_i32>)
// CHECK: %[[sq:.*]] = secret_sharing.mul %[[acc]], %[[acc]] : tensor<4x!additive_i32>
// CHECK: scf.yield %[[sq]] : tensor<4x!additive_i32>
// CHECK: %[[lw:.*]] = mpc.convert %[[loop]] : tensor<4x!additive_i32> to tensor<4x!wires_i32>
// CHECK: %[[cmp:.*]] = garbled_circuit.cmp sgt, %[[lw]], %[[y]] : tensor<4x!wires_i32>
// CHECK: %[[sel:.*]] = garbled_circuit.select %[[cmp]], %[[lw]], %[[y]] : tensor<4x!wires_i32>
// CHECK: return %[[sel]] : tensor<4x!wires_i32>
func.func @secret_tensor_loop_and_generic(
    %x: !secret.secret<tensor<4xi32>>,
    %y: !secret.secret<tensor<4xi32>>) -> !secret.secret<tensor<4xi32>> {
  %0 = secret.generic(%x: !secret.secret<tensor<4xi32>>,
                      %y: !secret.secret<tensor<4xi32>>) {
  ^body(%xv: tensor<4xi32>, %yv: tensor<4xi32>):
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %loop = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %xv) -> (tensor<4xi32>) {
      %sq = arith.muli %acc, %acc : tensor<4xi32>
      scf.yield %sq : tensor<4xi32>
    }
    %m = arith.maxsi %loop, %yv : tensor<4xi32>
    secret.yield %m : tensor<4xi32>
  } -> !secret.secret<tensor<4xi32>>
  return %0 : !secret.secret<tensor<4xi32>>
}

// Pinning a tensor `linalg.matmul` to a user-defined `mpc.kernel`.
// ANNOT: func.func @pinned_tensor_kernel_matmul(
// ANNOT: linalg.matmul {mpc.kernel = #mpc.kernel<@custom_matmul_gc>}
// CHECK: func.func @pinned_tensor_kernel_matmul(%[[a:.*]]: tensor<1x4x!wires_i32>, %[[b:.*]]: tensor<4x2x!wires_i32>, %[[init:.*]]: tensor<1x2x!wires_i32>) -> tensor<1x2x!wires_i32>
// CHECK: linalg.generic
// CHECK: garbled_circuit.mul
// CHECK: garbled_circuit.add
// CHECK: return %{{.*}} : tensor<1x2x!wires_i32>
func.func @pinned_tensor_kernel_matmul(
    %a: tensor<1x4xi32> {secret.secret},
    %b: tensor<4x2xi32> {secret.secret},
    %init: tensor<1x2xi32> {secret.secret}) -> tensor<1x2xi32> {
  %r = linalg.matmul {mpc.kernel = #mpc.kernel<@custom_matmul_gc>}
      ins(%a, %b : tensor<1x4xi32>, tensor<4x2xi32>)
      outs(%init : tensor<1x2xi32>) -> tensor<1x2xi32>
  return %r : tensor<1x2xi32>
}

// Pure data-movement named linalg ops on secret tensors (broadcast, transpose,
// fill, copy) stay readable with concrete MPC tensor types.
// CHECK: func.func @secret_linalg_data_movement(%[[v:.*]]: tensor<4x!additive_i32>, %[[s:.*]]: !additive_i32) -> tensor<2x4x!additive_i32>
// CHECK: %[[bc:.*]] = linalg.broadcast ins(%[[v]] : tensor<4x!additive_i32>) outs(%{{.*}} : tensor<4x2x!additive_i32>) dimensions = [1]
// CHECK: %[[tr:.*]] = linalg.transpose ins(%[[bc]] : tensor<4x2x!additive_i32>) outs(%{{.*}} : tensor<2x4x!additive_i32>) permutation = [1, 0]
// CHECK: %[[fl:.*]] = linalg.fill ins(%[[s]] : !additive_i32) outs(%{{.*}} : tensor<2x4x!additive_i32>) -> tensor<2x4x!additive_i32>
// CHECK: %[[cp:.*]] = linalg.copy ins(%[[tr]] : tensor<2x4x!additive_i32>) outs(%{{.*}} : tensor<2x4x!additive_i32>) -> tensor<2x4x!additive_i32>
// CHECK: %[[sum:.*]] = secret_sharing.add %[[cp]], %[[fl]] : tensor<2x4x!additive_i32>
// CHECK: return %[[sum]] : tensor<2x4x!additive_i32>
func.func @secret_linalg_data_movement(
    %v: tensor<4xi32> {secret.secret},
    %s: i32 {secret.secret}) -> tensor<2x4xi32> {
  %e42 = tensor.empty() : tensor<4x2xi32>
  %bc = linalg.broadcast ins(%v : tensor<4xi32>) outs(%e42 : tensor<4x2xi32>)
      dimensions = [1]
  %e24 = tensor.empty() : tensor<2x4xi32>
  %tr = linalg.transpose ins(%bc : tensor<4x2xi32>) outs(%e24 : tensor<2x4xi32>)
      permutation = [1, 0]
  %fl = linalg.fill ins(%s : i32) outs(%e24 : tensor<2x4xi32>) -> tensor<2x4xi32>
  %cp = linalg.copy ins(%tr : tensor<2x4xi32>) outs(%e24 : tensor<2x4xi32>)
      -> tensor<2x4xi32>
  %sum = arith.addi %cp, %fl : tensor<2x4xi32>
  return %sum : tensor<2x4xi32>
}
