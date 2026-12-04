// RUN: heir-opt --symbol-dce %s | FileCheck %s

// An op that is pinned to a kernel counts as a use of that kernel, so a
// private kernel is removed only if no op is pinned to it.

!additive = !secret_sharing.additive<i32>

// CHECK-NOT: @unused
mpc.kernel private @unused(%lhs: !additive, %rhs: !additive) -> !additive {
  %product = secret_sharing.mul %lhs, %rhs : !additive
  mpc.yield %product : !additive
}

// CHECK: mpc.kernel private @used
mpc.kernel private @used(%lhs: !additive, %rhs: !additive) -> !additive {
  %product = secret_sharing.mul %lhs, %rhs : !additive
  mpc.yield %product : !additive
}

// CHECK: mpc.kernel private @used_candidate
mpc.kernel private @used_candidate(%lhs: !additive, %rhs: !additive) -> !additive {
  %product = secret_sharing.mul %lhs, %rhs : !additive
  mpc.yield %product : !additive
}

// CHECK: func.func @pinned
func.func @pinned(%a: i32, %b: i32) -> i32 {
  // CHECK: arith.muli %{{.*}}, %{{.*}} {mpc.kernel = #mpc.kernel<@used>} : i32
  %product = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@used>} : i32
  // CHECK: arith.muli %{{.*}}, %{{.*}} {mpc.kernel_candidates = #mpc.kernel_candidates<[@used_candidate]>} : i32
  %product2 = arith.muli %product, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[@used_candidate]>} : i32
  return %product2 : i32
}
