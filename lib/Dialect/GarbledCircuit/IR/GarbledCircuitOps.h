#ifndef LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITOPS_H_
#define LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITOPS_H_

// NOLINTBEGIN(misc-include-cleaner): Required to define GarbledCircuitOps
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"           // from @llvm-project
#include "mlir/include/mlir/Interfaces/InferTypeOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
// NOLINTEND(misc-include-cleaner)

#define GET_OP_CLASSES
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h.inc"

#endif  // LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITOPS_H_
