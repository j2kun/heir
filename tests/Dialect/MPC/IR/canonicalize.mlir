// RUN: heir-opt --canonicalize %s | FileCheck %s

!additive = !secret_sharing.additive<i32>
!wires = !garbled_circuit.wires<i32>

// A conversion to the same type is removed.
// CHECK: func.func @same_type(%[[x:.*]]: !additive_i32) -> !additive_i32
func.func @same_type(%x: !additive) -> !additive {
  // CHECK-NOT: mpc.convert
  // CHECK: return %[[x]] : !additive_i32
  %0 = mpc.convert %x : !additive to !additive
  return %0 : !additive
}

// A conversion to another scheme and straight back is removed.
// CHECK: func.func @round_trip(%[[x:.*]]: !additive_i32) -> !additive_i32
func.func @round_trip(%x: !additive) -> !additive {
  // CHECK-NOT: mpc.convert
  // CHECK: return %[[x]] : !additive_i32
  %0 = mpc.convert %x : !additive to !wires
  %1 = mpc.convert %0 : !wires to !additive
  return %1 : !additive
}

// The first half of a round trip is kept if its result is used elsewhere.
// CHECK: func.func @round_trip_with_other_use(%[[x:.*]]: !additive_i32) -> (!additive_i32, !wires_i32)
func.func @round_trip_with_other_use(%x: !additive) -> (!additive, !wires) {
  // CHECK-NEXT: %[[x_wires:.*]] = mpc.convert %[[x]] : !additive_i32 to !wires_i32
  // CHECK-NEXT: return %[[x]], %[[x_wires]] : !additive_i32, !wires_i32
  %0 = mpc.convert %x : !additive to !wires
  %1 = mpc.convert %0 : !wires to !additive
  return %1, %0 : !additive, !wires
}

// A conversion between two schemes is kept.
// CHECK: func.func @one_way(%[[x:.*]]: !additive_i32) -> !wires_i32
func.func @one_way(%x: !additive) -> !wires {
  // CHECK-NEXT: %[[x_wires:.*]] = mpc.convert %[[x]] : !additive_i32 to !wires_i32
  // CHECK-NEXT: return %[[x_wires]] : !wires_i32
  %0 = mpc.convert %x : !additive to !wires
  return %0 : !wires
}

// A cleartext scheme conversion to the same scheme is removed.
// CHECK: func.func @convert_scheme_same(%[[x:.*]]: i32) -> i32
func.func @convert_scheme_same(%x: i32) -> i32 {
  // CHECK-NOT: mpc.convert_scheme
  // CHECK: return %[[x]] : i32
  %0 = mpc.convert_scheme %x : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"secret_sharing">
  return %0 : i32
}

// A cleartext scheme conversion round trip is removed.
// CHECK: func.func @convert_scheme_round_trip(%[[x:.*]]: i32) -> i32
func.func @convert_scheme_round_trip(%x: i32) -> i32 {
  // CHECK-NOT: mpc.convert_scheme
  // CHECK: return %[[x]] : i32
  %0 = mpc.convert_scheme %x : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
  %1 = mpc.convert_scheme %0 : i32 from #mpc.scheme<"garbled_circuit"> to #mpc.scheme<"secret_sharing">
  return %1 : i32
}
