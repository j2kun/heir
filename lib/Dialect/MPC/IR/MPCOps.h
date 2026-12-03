#ifndef LIB_DIALECT_MPC_IR_MPCOPS_H_
#define LIB_DIALECT_MPC_IR_MPCOPS_H_

// NOLINTBEGIN(misc-include-cleaner): Required to define MPCOps
#include "lib/Dialect/MPC/IR/MPCAttributes.h"
#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "mlir/include/mlir/IR/BuiltinOps.h"        // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/OpImplementation.h"  // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"       // from @llvm-project
#include "mlir/include/mlir/Interfaces/ControlFlowInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/InferTypeOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
// NOLINTEND(misc-include-cleaner)

#define GET_OP_CLASSES
#include "lib/Dialect/MPC/IR/MPCOps.h.inc"

#endif  // LIB_DIALECT_MPC_IR_MPCOPS_H_
