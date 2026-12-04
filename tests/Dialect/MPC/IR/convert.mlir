// RUN: heir-opt %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>

// CHECK: func.func @test_convert(%[[x:.*]]: !additive_i32, %[[y:.*]]: !wires_i32) -> (!wires_i32, !additive_i32)
func.func @test_convert(%x: !additive, %y: !wires) -> (!wires, !additive) {
  // CHECK: %[[x_wires:.*]] = mpc.convert %[[x]] : !additive_i32 to !wires_i32
  %x_wires = mpc.convert %x : !additive to !wires
  // CHECK: %[[y_shared:.*]] = mpc.convert %[[y]] : !wires_i32 to !additive_i32
  %y_shared = mpc.convert %y : !wires to !additive
  // CHECK: return %[[x_wires]], %[[y_shared]] : !wires_i32, !additive_i32
  return %x_wires, %y_shared : !wires, !additive
}

// CHECK: func.func @test_convert_scheme(%[[x:.*]]: i32, %[[s:.*]]: !secret.secret<i32>) -> (i32, !secret.secret<i32>)
func.func @test_convert_scheme(%x: i32, %s: !secret.secret<i32>) -> (i32, !secret.secret<i32>) {
  // CHECK: %[[x_gc:.*]] = mpc.convert_scheme %[[x]] : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  %x_gc = mpc.convert_scheme %x : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  // CHECK: %[[s_ss:.*]] = mpc.convert_scheme %[[s]] : !secret.secret<i32> from #mpc.scheme<"garbled_circuit"> to #mpc.scheme<"secret_sharing">
  %s_ss = mpc.convert_scheme %s : !secret.secret<i32> from #mpc.scheme<"garbled_circuit"> to #mpc.scheme<"secret_sharing">
  // CHECK: return %[[x_gc]], %[[s_ss]] : i32, !secret.secret<i32>
  return %x_gc, %s_ss : i32, !secret.secret<i32>
}

// CHECK: func.func @test_assign_scheme(%[[c:.*]]: i32) -> i32
func.func @test_assign_scheme(%c: i32) -> i32 {
  // CHECK: %[[a:.*]] = mpc.assign_scheme %[[c]] : i32 to #mpc.scheme<"secret_sharing">
  %a = mpc.assign_scheme %c : i32 to #mpc.scheme<"secret_sharing">
  // CHECK: return %[[a]] : i32
  return %a : i32
}

// CHECK: func.func @test_party_io(%[[x:.*]]: i32 {mpc.party = #mpc.party<"server">}, %[[pub:.*]]: i32) -> (i32 {mpc.party = #mpc.party<"all">})
func.func @test_party_io(
    %x: i32 {mpc.party = #mpc.party<"server">},
    %pub: i32) -> (i32 {mpc.party = #mpc.party<"all">}) {
  // CHECK: %[[in:.*]] = mpc.input %[[x]] : i32 -> !additive_i32 from #mpc.party<"server">
  %in = mpc.input %x : i32 -> !additive from #mpc.party<"server">
  // CHECK: %[[p:.*]] = mpc.from_public %[[pub]] : i32 -> !additive_i32
  %p = mpc.from_public %pub : i32 -> !additive
  // CHECK: %[[sum:.*]] = secret_sharing.add %[[in]], %[[p]] : !additive_i32
  %sum = secret_sharing.add %in, %p : !additive
  // CHECK: %[[out:.*]] = mpc.reveal %[[sum]] : !additive_i32 -> i32 to #mpc.party<"all">
  %out = mpc.reveal %sum : !additive -> i32 to #mpc.party<"all">
  // CHECK: return %[[out]] : i32
  return %out : i32
}

// CHECK: func.func @test_tensor_ops(%[[x:.*]]: tensor<2x4xi32> {mpc.party = #mpc.party<"server">}, %[[pub:.*]]: tensor<2x4xi32>) -> (tensor<2x4xi32> {mpc.party = #mpc.party<"all">})
func.func @test_tensor_ops(
    %x: tensor<2x4xi32> {mpc.party = #mpc.party<"server">},
    %pub: tensor<2x4xi32>) -> (tensor<2x4xi32> {mpc.party = #mpc.party<"all">}) {
  // CHECK: %[[in:.*]] = mpc.input %[[x]] : tensor<2x4xi32> -> tensor<2x4x!additive_i32> from #mpc.party<"server">
  %in = mpc.input %x : tensor<2x4xi32> -> tensor<2x4x!additive> from #mpc.party<"server">
  // CHECK: %[[p:.*]] = mpc.from_public %[[pub]] : tensor<2x4xi32> -> tensor<2x4x!additive_i32>
  %p = mpc.from_public %pub : tensor<2x4xi32> -> tensor<2x4x!additive>
  // CHECK: %[[sum:.*]] = secret_sharing.add %[[in]], %[[p]] : tensor<2x4x!additive_i32>
  %sum = secret_sharing.add %in, %p : tensor<2x4x!additive>
  // CHECK: %[[w:.*]] = mpc.convert %[[sum]] : tensor<2x4x!additive_i32> to tensor<2x4x!wires_i32>
  %w = mpc.convert %sum : tensor<2x4x!additive> to tensor<2x4x!wires>
  // CHECK: %[[out:.*]] = mpc.reveal %[[w]] : tensor<2x4x!wires_i32> -> tensor<2x4xi32> to #mpc.party<"all">
  %out = mpc.reveal %w : tensor<2x4x!wires> -> tensor<2x4xi32> to #mpc.party<"all">
  // CHECK: return %[[out]] : tensor<2x4xi32>
  return %out : tensor<2x4xi32>
}
