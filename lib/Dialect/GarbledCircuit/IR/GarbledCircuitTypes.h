#ifndef LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITTYPES_H_
#define LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITTYPES_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"
#include "lib/Dialect/HEIRInterfaces.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "mlir/include/mlir/IR/OpImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_TYPEDEF_CLASSES
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h.inc"

namespace mlir {
namespace heir {
namespace garbled_circuit {

// Returns the type of a single garbled bit, `!garbled_circuit.wires<i1>`, in
// the same context as `type`.
Type getGarbledBitType(Type type);

}  // namespace garbled_circuit
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITTYPES_H_
