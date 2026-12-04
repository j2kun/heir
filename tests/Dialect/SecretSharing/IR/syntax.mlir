// RUN: heir-opt %s | FileCheck %s

// The type is printed through an alias derived from its cleartext type.
// CHECK: !additive_i32 = !secret_sharing.additive<i32>
!additive = !secret_sharing.additive<i32>

// CHECK: func.func @test_ops(%[[x:.*]]: !additive_i32, %[[y:.*]]: !additive_i32) -> !additive_i32
func.func @test_ops(%x: !additive, %y: !additive) -> !additive {
  // CHECK: %[[sum:.*]] = secret_sharing.add %[[x]], %[[y]] : !additive_i32
  %sum = secret_sharing.add %x, %y : !additive
  // CHECK: %[[difference:.*]] = secret_sharing.sub %[[sum]], %[[y]] : !additive_i32
  %difference = secret_sharing.sub %sum, %y : !additive
  // CHECK: %[[product:.*]] = secret_sharing.mul %[[difference]], %[[x]] : !additive_i32
  %product = secret_sharing.mul %difference, %x : !additive
  // CHECK: return %[[product]] : !additive_i32
  return %product : !additive
}

// CHECK: func.func @test_tensor_ops(%[[x:.*]]: tensor<2x4x!additive_i32>, %[[y:.*]]: tensor<2x4x!additive_i32>) -> tensor<2x4x!additive_i32>
func.func @test_tensor_ops(%x: tensor<2x4x!additive>, %y: tensor<2x4x!additive>) -> tensor<2x4x!additive> {
  // CHECK: %[[sum:.*]] = secret_sharing.add %[[x]], %[[y]] : tensor<2x4x!additive_i32>
  %sum = secret_sharing.add %x, %y : tensor<2x4x!additive>
  // CHECK: %[[diff:.*]] = secret_sharing.sub %[[sum]], %[[y]] : tensor<2x4x!additive_i32>
  %diff = secret_sharing.sub %sum, %y : tensor<2x4x!additive>
  // CHECK: %[[prod:.*]] = secret_sharing.mul %[[diff]], %[[x]] : tensor<2x4x!additive_i32>
  %prod = secret_sharing.mul %diff, %x : tensor<2x4x!additive>
  // CHECK: return %[[prod]] : tensor<2x4x!additive_i32>
  return %prod : tensor<2x4x!additive>
}
