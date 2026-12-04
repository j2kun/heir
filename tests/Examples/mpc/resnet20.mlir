// RUN: heir-opt --mpc-partition %s | FileCheck %s --check-prefix=ANNOT
// RUN: heir-opt --mpc-partition --mpc-implement-kernels %s | FileCheck %s

// Full 20-layer CIFAR-10 ResNet-20 (folded BatchNorm, i32 fixed-point with
// scale 2^8): 1 stem conv + 3 stages x 3 residual blocks (with 1x1 stride-2
// projection shortcuts on stages 2 and 3) + 8x8 global avgpool + 64->10 FC.
// Demonstrates tensor/linalg MPC partitioning and concrete lowering at real
// CNN scale (~270K weights, ~40.8M MACs).

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// ANNOT: func.func @resnet20_cifar10(
// All 21 convolutions (19 3x3 + 2 1x1 projection shortcuts) and the final
// FC matmul are assigned to secret_sharing, while all 19 shift+ReLU blocks
// and the global average-pool shift are assigned to garbled_circuit.
// ANNOT-COUNT-21: linalg.conv_2d_nchw_fchw {mpc.scheme = #mpc.scheme<"secret_sharing">
// ANNOT: linalg.pooling_nchw_sum {mpc.scheme = #mpc.scheme<"secret_sharing">
// ANNOT: linalg.matmul {mpc.scheme = #mpc.scheme<"secret_sharing">}

// CHECK: func.func @resnet20_cifar10(%[[img:.*]]: tensor<1x3x32x32xi32>) -> tensor<1x10xi32>
// CHECK: mpc.input %[[img]] : tensor<1x3x32x32xi32> -> tensor<1x3x32x32x!additive_i32> from #mpc.party<"client">
// CHECK: secret_sharing.mul
// CHECK: mpc.convert %{{.*}} : tensor<1x16x32x32x!additive_i32> to tensor<1x16x32x32x!wires_i32>
// CHECK: garbled_circuit.shrsi %{{.*}}, 8 : !wires_i32
// CHECK: garbled_circuit.cmp sgt
// CHECK: garbled_circuit.select
// CHECK: garbled_circuit.shrsi %{{.*}}, 6 : !wires_i32
// CHECK: tensor.collapse_shape %{{.*}} : tensor<1x64x1x1x!additive_i32> into tensor<1x64x!additive_i32>
// CHECK: mpc.reveal %{{.*}} : tensor<1x10x!additive_i32> -> tensor<1x10xi32> to #mpc.party<"all">
// CHECK: return %{{.*}} : tensor<1x10xi32>

func.func @resnet20_cifar10(
    %img: tensor<1x3x32x32xi32> {mpc.party = #mpc.party<"client">})
    -> (tensor<1x10xi32> {mpc.party = #mpc.party<"all">}) {
  %c0 = arith.constant 0 : i32
  %c6 = arith.constant 6 : i32
  %c8 = arith.constant 8 : i32
  // Stem: 3x3 conv (3 -> 16, 32x32) + shift/ReLU
  %stem_pad = tensor.pad %img low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x3x32x32xi32> to tensor<1x3x34x34xi32>
  %w_stem = arith.constant dense<1> : tensor<16x3x3x3xi32>
  %b_stem = arith.constant dense<0> : tensor<16xi32>
  %e_1x16x32x32 = tensor.empty() : tensor<1x16x32x32xi32>
  %stem_bias = linalg.broadcast ins(%b_stem : tensor<16xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) dimensions = [0, 2, 3]
  %stem = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%stem_pad, %w_stem : tensor<1x3x34x34xi32>, tensor<16x3x3x3xi32>) outs(%stem_bias : tensor<1x16x32x32xi32>) -> tensor<1x16x32x32xi32>
  %stem_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%stem : tensor<1x16x32x32xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x16x32x32xi32>
  // Stage 1 Block 0: 16->16, stride=1
  %s1_b0_c1_pad = tensor.pad %stem_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x16x32x32xi32> to tensor<1x16x34x34xi32>
  %w_s1_b0_c1 = arith.constant dense<1> : tensor<16x16x3x3xi32>
  %b_s1_b0_c1 = arith.constant dense<0> : tensor<16xi32>
  %s1_b0_c1_bias = linalg.broadcast ins(%b_s1_b0_c1 : tensor<16xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) dimensions = [0, 2, 3]
  %s1_b0_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s1_b0_c1_pad, %w_s1_b0_c1 : tensor<1x16x34x34xi32>, tensor<16x16x3x3xi32>) outs(%s1_b0_c1_bias : tensor<1x16x32x32xi32>) -> tensor<1x16x32x32xi32>
  %s1_b0_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s1_b0_c1 : tensor<1x16x32x32xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x16x32x32xi32>
  %s1_b0_c2_pad = tensor.pad %s1_b0_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x16x32x32xi32> to tensor<1x16x34x34xi32>
  %w_s1_b0_c2 = arith.constant dense<1> : tensor<16x16x3x3xi32>
  %b_s1_b0_c2 = arith.constant dense<0> : tensor<16xi32>
  %s1_b0_c2_bias = linalg.broadcast ins(%b_s1_b0_c2 : tensor<16xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) dimensions = [0, 2, 3]
  %s1_b0_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s1_b0_c2_pad, %w_s1_b0_c2 : tensor<1x16x34x34xi32>, tensor<16x16x3x3xi32>) outs(%s1_b0_c2_bias : tensor<1x16x32x32xi32>) -> tensor<1x16x32x32xi32>
  %c256_1 = arith.constant dense<256> : tensor<1x16x32x32xi32>
  %s1_b0_skip_scaled = arith.muli %stem_relu, %c256_1 : tensor<1x16x32x32xi32>
  %s1_b0_res_add = arith.addi %s1_b0_c2, %s1_b0_skip_scaled : tensor<1x16x32x32xi32>
  %s1_b0_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s1_b0_res_add : tensor<1x16x32x32xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x16x32x32xi32>
  // Stage 1 Block 1: 16->16, stride=1
  %s1_b1_c1_pad = tensor.pad %s1_b0_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x16x32x32xi32> to tensor<1x16x34x34xi32>
  %w_s1_b1_c1 = arith.constant dense<1> : tensor<16x16x3x3xi32>
  %b_s1_b1_c1 = arith.constant dense<0> : tensor<16xi32>
  %s1_b1_c1_bias = linalg.broadcast ins(%b_s1_b1_c1 : tensor<16xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) dimensions = [0, 2, 3]
  %s1_b1_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s1_b1_c1_pad, %w_s1_b1_c1 : tensor<1x16x34x34xi32>, tensor<16x16x3x3xi32>) outs(%s1_b1_c1_bias : tensor<1x16x32x32xi32>) -> tensor<1x16x32x32xi32>
  %s1_b1_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s1_b1_c1 : tensor<1x16x32x32xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x16x32x32xi32>
  %s1_b1_c2_pad = tensor.pad %s1_b1_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x16x32x32xi32> to tensor<1x16x34x34xi32>
  %w_s1_b1_c2 = arith.constant dense<1> : tensor<16x16x3x3xi32>
  %b_s1_b1_c2 = arith.constant dense<0> : tensor<16xi32>
  %s1_b1_c2_bias = linalg.broadcast ins(%b_s1_b1_c2 : tensor<16xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) dimensions = [0, 2, 3]
  %s1_b1_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s1_b1_c2_pad, %w_s1_b1_c2 : tensor<1x16x34x34xi32>, tensor<16x16x3x3xi32>) outs(%s1_b1_c2_bias : tensor<1x16x32x32xi32>) -> tensor<1x16x32x32xi32>
  %c256_2 = arith.constant dense<256> : tensor<1x16x32x32xi32>
  %s1_b1_skip_scaled = arith.muli %s1_b0_relu, %c256_2 : tensor<1x16x32x32xi32>
  %s1_b1_res_add = arith.addi %s1_b1_c2, %s1_b1_skip_scaled : tensor<1x16x32x32xi32>
  %s1_b1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s1_b1_res_add : tensor<1x16x32x32xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x16x32x32xi32>
  // Stage 1 Block 2: 16->16, stride=1
  %s1_b2_c1_pad = tensor.pad %s1_b1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x16x32x32xi32> to tensor<1x16x34x34xi32>
  %w_s1_b2_c1 = arith.constant dense<1> : tensor<16x16x3x3xi32>
  %b_s1_b2_c1 = arith.constant dense<0> : tensor<16xi32>
  %s1_b2_c1_bias = linalg.broadcast ins(%b_s1_b2_c1 : tensor<16xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) dimensions = [0, 2, 3]
  %s1_b2_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s1_b2_c1_pad, %w_s1_b2_c1 : tensor<1x16x34x34xi32>, tensor<16x16x3x3xi32>) outs(%s1_b2_c1_bias : tensor<1x16x32x32xi32>) -> tensor<1x16x32x32xi32>
  %s1_b2_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s1_b2_c1 : tensor<1x16x32x32xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x16x32x32xi32>
  %s1_b2_c2_pad = tensor.pad %s1_b2_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x16x32x32xi32> to tensor<1x16x34x34xi32>
  %w_s1_b2_c2 = arith.constant dense<1> : tensor<16x16x3x3xi32>
  %b_s1_b2_c2 = arith.constant dense<0> : tensor<16xi32>
  %s1_b2_c2_bias = linalg.broadcast ins(%b_s1_b2_c2 : tensor<16xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) dimensions = [0, 2, 3]
  %s1_b2_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s1_b2_c2_pad, %w_s1_b2_c2 : tensor<1x16x34x34xi32>, tensor<16x16x3x3xi32>) outs(%s1_b2_c2_bias : tensor<1x16x32x32xi32>) -> tensor<1x16x32x32xi32>
  %c256_3 = arith.constant dense<256> : tensor<1x16x32x32xi32>
  %s1_b2_skip_scaled = arith.muli %s1_b1_relu, %c256_3 : tensor<1x16x32x32xi32>
  %s1_b2_res_add = arith.addi %s1_b2_c2, %s1_b2_skip_scaled : tensor<1x16x32x32xi32>
  %s1_b2_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s1_b2_res_add : tensor<1x16x32x32xi32>) outs(%e_1x16x32x32 : tensor<1x16x32x32xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x16x32x32xi32>
  // Stage 2 Block 0: 16->32, stride=2
  %s2_b0_c1_pad = tensor.pad %s1_b2_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x16x32x32xi32> to tensor<1x16x34x34xi32>
  %w_s2_b0_c1 = arith.constant dense<1> : tensor<32x16x3x3xi32>
  %b_s2_b0_c1 = arith.constant dense<0> : tensor<32xi32>
  %e_1x32x16x16 = tensor.empty() : tensor<1x32x16x16xi32>
  %s2_b0_c1_bias = linalg.broadcast ins(%b_s2_b0_c1 : tensor<32xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) dimensions = [0, 2, 3]
  %s2_b0_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%s2_b0_c1_pad, %w_s2_b0_c1 : tensor<1x16x34x34xi32>, tensor<32x16x3x3xi32>) outs(%s2_b0_c1_bias : tensor<1x32x16x16xi32>) -> tensor<1x32x16x16xi32>
  %s2_b0_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s2_b0_c1 : tensor<1x32x16x16xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x32x16x16xi32>
  %s2_b0_c2_pad = tensor.pad %s2_b0_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x32x16x16xi32> to tensor<1x32x18x18xi32>
  %w_s2_b0_c2 = arith.constant dense<1> : tensor<32x32x3x3xi32>
  %b_s2_b0_c2 = arith.constant dense<0> : tensor<32xi32>
  %s2_b0_c2_bias = linalg.broadcast ins(%b_s2_b0_c2 : tensor<32xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) dimensions = [0, 2, 3]
  %s2_b0_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s2_b0_c2_pad, %w_s2_b0_c2 : tensor<1x32x18x18xi32>, tensor<32x32x3x3xi32>) outs(%s2_b0_c2_bias : tensor<1x32x16x16xi32>) -> tensor<1x32x16x16xi32>
  %w_s2_b0_ds = arith.constant dense<1> : tensor<32x16x1x1xi32>
  %b_s2_b0_ds = arith.constant dense<0> : tensor<32xi32>
  %s2_b0_ds_bias = linalg.broadcast ins(%b_s2_b0_ds : tensor<32xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) dimensions = [0, 2, 3]
  %s2_b0_ds = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%s1_b2_relu, %w_s2_b0_ds : tensor<1x16x32x32xi32>, tensor<32x16x1x1xi32>) outs(%s2_b0_ds_bias : tensor<1x32x16x16xi32>) -> tensor<1x32x16x16xi32>
  %s2_b0_res_add = arith.addi %s2_b0_c2, %s2_b0_ds : tensor<1x32x16x16xi32>
  %s2_b0_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s2_b0_res_add : tensor<1x32x16x16xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x32x16x16xi32>
  // Stage 2 Block 1: 32->32, stride=1
  %s2_b1_c1_pad = tensor.pad %s2_b0_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x32x16x16xi32> to tensor<1x32x18x18xi32>
  %w_s2_b1_c1 = arith.constant dense<1> : tensor<32x32x3x3xi32>
  %b_s2_b1_c1 = arith.constant dense<0> : tensor<32xi32>
  %s2_b1_c1_bias = linalg.broadcast ins(%b_s2_b1_c1 : tensor<32xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) dimensions = [0, 2, 3]
  %s2_b1_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s2_b1_c1_pad, %w_s2_b1_c1 : tensor<1x32x18x18xi32>, tensor<32x32x3x3xi32>) outs(%s2_b1_c1_bias : tensor<1x32x16x16xi32>) -> tensor<1x32x16x16xi32>
  %s2_b1_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s2_b1_c1 : tensor<1x32x16x16xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x32x16x16xi32>
  %s2_b1_c2_pad = tensor.pad %s2_b1_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x32x16x16xi32> to tensor<1x32x18x18xi32>
  %w_s2_b1_c2 = arith.constant dense<1> : tensor<32x32x3x3xi32>
  %b_s2_b1_c2 = arith.constant dense<0> : tensor<32xi32>
  %s2_b1_c2_bias = linalg.broadcast ins(%b_s2_b1_c2 : tensor<32xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) dimensions = [0, 2, 3]
  %s2_b1_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s2_b1_c2_pad, %w_s2_b1_c2 : tensor<1x32x18x18xi32>, tensor<32x32x3x3xi32>) outs(%s2_b1_c2_bias : tensor<1x32x16x16xi32>) -> tensor<1x32x16x16xi32>
  %c256_4 = arith.constant dense<256> : tensor<1x32x16x16xi32>
  %s2_b1_skip_scaled = arith.muli %s2_b0_relu, %c256_4 : tensor<1x32x16x16xi32>
  %s2_b1_res_add = arith.addi %s2_b1_c2, %s2_b1_skip_scaled : tensor<1x32x16x16xi32>
  %s2_b1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s2_b1_res_add : tensor<1x32x16x16xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x32x16x16xi32>
  // Stage 2 Block 2: 32->32, stride=1
  %s2_b2_c1_pad = tensor.pad %s2_b1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x32x16x16xi32> to tensor<1x32x18x18xi32>
  %w_s2_b2_c1 = arith.constant dense<1> : tensor<32x32x3x3xi32>
  %b_s2_b2_c1 = arith.constant dense<0> : tensor<32xi32>
  %s2_b2_c1_bias = linalg.broadcast ins(%b_s2_b2_c1 : tensor<32xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) dimensions = [0, 2, 3]
  %s2_b2_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s2_b2_c1_pad, %w_s2_b2_c1 : tensor<1x32x18x18xi32>, tensor<32x32x3x3xi32>) outs(%s2_b2_c1_bias : tensor<1x32x16x16xi32>) -> tensor<1x32x16x16xi32>
  %s2_b2_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s2_b2_c1 : tensor<1x32x16x16xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x32x16x16xi32>
  %s2_b2_c2_pad = tensor.pad %s2_b2_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x32x16x16xi32> to tensor<1x32x18x18xi32>
  %w_s2_b2_c2 = arith.constant dense<1> : tensor<32x32x3x3xi32>
  %b_s2_b2_c2 = arith.constant dense<0> : tensor<32xi32>
  %s2_b2_c2_bias = linalg.broadcast ins(%b_s2_b2_c2 : tensor<32xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) dimensions = [0, 2, 3]
  %s2_b2_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s2_b2_c2_pad, %w_s2_b2_c2 : tensor<1x32x18x18xi32>, tensor<32x32x3x3xi32>) outs(%s2_b2_c2_bias : tensor<1x32x16x16xi32>) -> tensor<1x32x16x16xi32>
  %c256_5 = arith.constant dense<256> : tensor<1x32x16x16xi32>
  %s2_b2_skip_scaled = arith.muli %s2_b1_relu, %c256_5 : tensor<1x32x16x16xi32>
  %s2_b2_res_add = arith.addi %s2_b2_c2, %s2_b2_skip_scaled : tensor<1x32x16x16xi32>
  %s2_b2_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s2_b2_res_add : tensor<1x32x16x16xi32>) outs(%e_1x32x16x16 : tensor<1x32x16x16xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x32x16x16xi32>
  // Stage 3 Block 0: 32->64, stride=2
  %s3_b0_c1_pad = tensor.pad %s2_b2_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x32x16x16xi32> to tensor<1x32x18x18xi32>
  %w_s3_b0_c1 = arith.constant dense<1> : tensor<64x32x3x3xi32>
  %b_s3_b0_c1 = arith.constant dense<0> : tensor<64xi32>
  %e_1x64x8x8 = tensor.empty() : tensor<1x64x8x8xi32>
  %s3_b0_c1_bias = linalg.broadcast ins(%b_s3_b0_c1 : tensor<64xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) dimensions = [0, 2, 3]
  %s3_b0_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%s3_b0_c1_pad, %w_s3_b0_c1 : tensor<1x32x18x18xi32>, tensor<64x32x3x3xi32>) outs(%s3_b0_c1_bias : tensor<1x64x8x8xi32>) -> tensor<1x64x8x8xi32>
  %s3_b0_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s3_b0_c1 : tensor<1x64x8x8xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x64x8x8xi32>
  %s3_b0_c2_pad = tensor.pad %s3_b0_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x64x8x8xi32> to tensor<1x64x10x10xi32>
  %w_s3_b0_c2 = arith.constant dense<1> : tensor<64x64x3x3xi32>
  %b_s3_b0_c2 = arith.constant dense<0> : tensor<64xi32>
  %s3_b0_c2_bias = linalg.broadcast ins(%b_s3_b0_c2 : tensor<64xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) dimensions = [0, 2, 3]
  %s3_b0_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s3_b0_c2_pad, %w_s3_b0_c2 : tensor<1x64x10x10xi32>, tensor<64x64x3x3xi32>) outs(%s3_b0_c2_bias : tensor<1x64x8x8xi32>) -> tensor<1x64x8x8xi32>
  %w_s3_b0_ds = arith.constant dense<1> : tensor<64x32x1x1xi32>
  %b_s3_b0_ds = arith.constant dense<0> : tensor<64xi32>
  %s3_b0_ds_bias = linalg.broadcast ins(%b_s3_b0_ds : tensor<64xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) dimensions = [0, 2, 3]
  %s3_b0_ds = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%s2_b2_relu, %w_s3_b0_ds : tensor<1x32x16x16xi32>, tensor<64x32x1x1xi32>) outs(%s3_b0_ds_bias : tensor<1x64x8x8xi32>) -> tensor<1x64x8x8xi32>
  %s3_b0_res_add = arith.addi %s3_b0_c2, %s3_b0_ds : tensor<1x64x8x8xi32>
  %s3_b0_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s3_b0_res_add : tensor<1x64x8x8xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x64x8x8xi32>
  // Stage 3 Block 1: 64->64, stride=1
  %s3_b1_c1_pad = tensor.pad %s3_b0_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x64x8x8xi32> to tensor<1x64x10x10xi32>
  %w_s3_b1_c1 = arith.constant dense<1> : tensor<64x64x3x3xi32>
  %b_s3_b1_c1 = arith.constant dense<0> : tensor<64xi32>
  %s3_b1_c1_bias = linalg.broadcast ins(%b_s3_b1_c1 : tensor<64xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) dimensions = [0, 2, 3]
  %s3_b1_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s3_b1_c1_pad, %w_s3_b1_c1 : tensor<1x64x10x10xi32>, tensor<64x64x3x3xi32>) outs(%s3_b1_c1_bias : tensor<1x64x8x8xi32>) -> tensor<1x64x8x8xi32>
  %s3_b1_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s3_b1_c1 : tensor<1x64x8x8xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x64x8x8xi32>
  %s3_b1_c2_pad = tensor.pad %s3_b1_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x64x8x8xi32> to tensor<1x64x10x10xi32>
  %w_s3_b1_c2 = arith.constant dense<1> : tensor<64x64x3x3xi32>
  %b_s3_b1_c2 = arith.constant dense<0> : tensor<64xi32>
  %s3_b1_c2_bias = linalg.broadcast ins(%b_s3_b1_c2 : tensor<64xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) dimensions = [0, 2, 3]
  %s3_b1_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s3_b1_c2_pad, %w_s3_b1_c2 : tensor<1x64x10x10xi32>, tensor<64x64x3x3xi32>) outs(%s3_b1_c2_bias : tensor<1x64x8x8xi32>) -> tensor<1x64x8x8xi32>
  %c256_6 = arith.constant dense<256> : tensor<1x64x8x8xi32>
  %s3_b1_skip_scaled = arith.muli %s3_b0_relu, %c256_6 : tensor<1x64x8x8xi32>
  %s3_b1_res_add = arith.addi %s3_b1_c2, %s3_b1_skip_scaled : tensor<1x64x8x8xi32>
  %s3_b1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s3_b1_res_add : tensor<1x64x8x8xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x64x8x8xi32>
  // Stage 3 Block 2: 64->64, stride=1
  %s3_b2_c1_pad = tensor.pad %s3_b1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x64x8x8xi32> to tensor<1x64x10x10xi32>
  %w_s3_b2_c1 = arith.constant dense<1> : tensor<64x64x3x3xi32>
  %b_s3_b2_c1 = arith.constant dense<0> : tensor<64xi32>
  %s3_b2_c1_bias = linalg.broadcast ins(%b_s3_b2_c1 : tensor<64xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) dimensions = [0, 2, 3]
  %s3_b2_c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s3_b2_c1_pad, %w_s3_b2_c1 : tensor<1x64x10x10xi32>, tensor<64x64x3x3xi32>) outs(%s3_b2_c1_bias : tensor<1x64x8x8xi32>) -> tensor<1x64x8x8xi32>
  %s3_b2_c1_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s3_b2_c1 : tensor<1x64x8x8xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x64x8x8xi32>
  %s3_b2_c2_pad = tensor.pad %s3_b2_c1_relu low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%d0: index, %d1: index, %d2: index, %d3: index):
    tensor.yield %c0 : i32
  } : tensor<1x64x8x8xi32> to tensor<1x64x10x10xi32>
  %w_s3_b2_c2 = arith.constant dense<1> : tensor<64x64x3x3xi32>
  %b_s3_b2_c2 = arith.constant dense<0> : tensor<64xi32>
  %s3_b2_c2_bias = linalg.broadcast ins(%b_s3_b2_c2 : tensor<64xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) dimensions = [0, 2, 3]
  %s3_b2_c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s3_b2_c2_pad, %w_s3_b2_c2 : tensor<1x64x10x10xi32>, tensor<64x64x3x3xi32>) outs(%s3_b2_c2_bias : tensor<1x64x8x8xi32>) -> tensor<1x64x8x8xi32>
  %c256_7 = arith.constant dense<256> : tensor<1x64x8x8xi32>
  %s3_b2_skip_scaled = arith.muli %s3_b1_relu, %c256_7 : tensor<1x64x8x8xi32>
  %s3_b2_res_add = arith.addi %s3_b2_c2, %s3_b2_skip_scaled : tensor<1x64x8x8xi32>
  %s3_b2_relu = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%s3_b2_res_add : tensor<1x64x8x8xi32>) outs(%e_1x64x8x8 : tensor<1x64x8x8xi32>) {
  ^bb0(%in: i32, %out: i32):
    %sh = arith.shrsi %in, %c8 : i32
    %r = arith.maxsi %sh, %c0 : i32
    linalg.yield %r : i32
  } -> tensor<1x64x8x8xi32>
  // Global average pooling (8x8 -> 1x1, exact /64 via shrsi 6)
  %e_8x8 = tensor.empty() : tensor<8x8xi32>
  %e_1x64x1x1 = tensor.empty() : tensor<1x64x1x1xi32>
  %z_pool = linalg.fill ins(%c0 : i32) outs(%e_1x64x1x1 : tensor<1x64x1x1xi32>) -> tensor<1x64x1x1xi32>
  %pool_sum = linalg.pooling_nchw_sum {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%s3_b2_relu, %e_8x8 : tensor<1x64x8x8xi32>, tensor<8x8xi32>) outs(%z_pool : tensor<1x64x1x1xi32>) -> tensor<1x64x1x1xi32>
  %pool_avg = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%pool_sum : tensor<1x64x1x1xi32>) outs(%e_1x64x1x1 : tensor<1x64x1x1xi32>) {
  ^bb0(%in: i32, %out: i32):
    %q = arith.shrsi %in, %c6 : i32
    linalg.yield %q : i32
  } -> tensor<1x64x1x1xi32>
  // Flatten and final FC layer (64 -> 10)
  %flat = tensor.collapse_shape %pool_avg [[0], [1, 2, 3]] : tensor<1x64x1x1xi32> into tensor<1x64xi32>
  %w_fc = arith.constant dense<1> : tensor<64x10xi32>
  %b_fc = arith.constant dense<0> : tensor<10xi32>
  %e_1x10 = tensor.empty() : tensor<1x10xi32>
  %bias_fc = linalg.broadcast ins(%b_fc : tensor<10xi32>) outs(%e_1x10 : tensor<1x10xi32>) dimensions = [0]
  %logits = linalg.matmul ins(%flat, %w_fc : tensor<1x64xi32>, tensor<64x10xi32>) outs(%bias_fc : tensor<1x10xi32>) -> tensor<1x10xi32>
  return %logits : tensor<1x10xi32>
}
