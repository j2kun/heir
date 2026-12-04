// RUN: heir-opt %s | FileCheck %s

// The types are printed through aliases derived from their cleartext types.
// CHECK-DAG: !wires_i1 = !garbled_circuit.wires<i1>
// CHECK-DAG: !wires_i32 = !garbled_circuit.wires<i32>
!wires = !garbled_circuit.wires<i32>
!wire = !garbled_circuit.wires<i1>

// CHECK: func.func @test_arithmetic(%[[x:.*]]: !wires_i32, %[[y:.*]]: !wires_i32) -> !wires_i32
func.func @test_arithmetic(%x: !wires, %y: !wires) -> !wires {
  // CHECK: %[[sum:.*]] = garbled_circuit.add %[[x]], %[[y]] : !wires_i32
  %sum = garbled_circuit.add %x, %y : !wires
  // CHECK: %[[difference:.*]] = garbled_circuit.sub %[[sum]], %[[y]] : !wires_i32
  %difference = garbled_circuit.sub %sum, %y : !wires
  // CHECK: %[[product:.*]] = garbled_circuit.mul %[[difference]], %[[x]] : !wires_i32
  %product = garbled_circuit.mul %difference, %x : !wires
  // CHECK: return %[[product]] : !wires_i32
  return %product : !wires
}

// The type written after a comparison is the type of its operands. Its result
// is always a single garbled bit.
// CHECK: func.func @test_cmp(%[[x:.*]]: !wires_i32, %[[y:.*]]: !wires_i32) -> (!wires_i1, !wires_i1)
func.func @test_cmp(%x: !wires, %y: !wires) -> (!wire, !wire) {
  // CHECK: %[[equal:.*]] = garbled_circuit.cmp eq, %[[x]], %[[y]] : !wires_i32
  %equal = garbled_circuit.cmp eq, %x, %y : !wires
  // CHECK: %[[less:.*]] = garbled_circuit.cmp slt, %[[x]], %[[y]] : !wires_i32
  %less = garbled_circuit.cmp slt, %x, %y : !wires
  // CHECK: return %[[equal]], %[[less]] : !wires_i1, !wires_i1
  return %equal, %less : !wire, !wire
}

// The type written after a selection is the type of the values selected
// between. Its condition is always a single garbled bit.
// CHECK: func.func @test_select(%[[x:.*]]: !wires_i32, %[[y:.*]]: !wires_i32) -> !wires_i32
func.func @test_select(%x: !wires, %y: !wires) -> !wires {
  // CHECK: %[[less:.*]] = garbled_circuit.cmp ult, %[[x]], %[[y]] : !wires_i32
  %less = garbled_circuit.cmp ult, %x, %y : !wires
  // CHECK: %[[min:.*]] = garbled_circuit.select %[[less]], %[[x]], %[[y]] : !wires_i32
  %min = garbled_circuit.select %less, %x, %y : !wires
  // CHECK: return %[[min]] : !wires_i32
  return %min : !wires
}

// CHECK: func.func @test_shrsi(%[[x:.*]]: !wires_i32) -> !wires_i32
func.func @test_shrsi(%x: !wires) -> !wires {
  // CHECK: %[[s:.*]] = garbled_circuit.shrsi %[[x]], 8 : !wires_i32
  %s = garbled_circuit.shrsi %x, 8 : !wires
  // CHECK: return %[[s]] : !wires_i32
  return %s : !wires
}

// CHECK: func.func @test_tensor_ops(%[[x:.*]]: tensor<2x4x!wires_i32>, %[[y:.*]]: tensor<2x4x!wires_i32>) -> tensor<2x4x!wires_i32>
func.func @test_tensor_ops(%x: tensor<2x4x!wires>, %y: tensor<2x4x!wires>) -> tensor<2x4x!wires> {
  // CHECK: %[[sum:.*]] = garbled_circuit.add %[[x]], %[[y]] : tensor<2x4x!wires_i32>
  %sum = garbled_circuit.add %x, %y : tensor<2x4x!wires>
  // CHECK: %[[diff:.*]] = garbled_circuit.sub %[[sum]], %[[y]] : tensor<2x4x!wires_i32>
  %diff = garbled_circuit.sub %sum, %y : tensor<2x4x!wires>
  // CHECK: %[[prod:.*]] = garbled_circuit.mul %[[diff]], %[[x]] : tensor<2x4x!wires_i32>
  %prod = garbled_circuit.mul %diff, %x : tensor<2x4x!wires>
  // CHECK: %[[shr:.*]] = garbled_circuit.shrsi %[[prod]], 6 : tensor<2x4x!wires_i32>
  %shr = garbled_circuit.shrsi %prod, 6 : tensor<2x4x!wires>
  // CHECK: %[[cmp:.*]] = garbled_circuit.cmp sgt, %[[shr]], %[[y]] : tensor<2x4x!wires_i32>
  %cmp = garbled_circuit.cmp sgt, %shr, %y : tensor<2x4x!wires>
  // CHECK: %[[sel:.*]] = garbled_circuit.select %[[cmp]], %[[shr]], %[[y]] : tensor<2x4x!wires_i32>
  %sel = garbled_circuit.select %cmp, %shr, %y : tensor<2x4x!wires>
  // CHECK: return %[[sel]] : tensor<2x4x!wires_i32>
  return %sel : tensor<2x4x!wires>
}
