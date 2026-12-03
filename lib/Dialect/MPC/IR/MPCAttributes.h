#ifndef LIB_DIALECT_MPC_IR_MPCATTRIBUTES_H_
#define LIB_DIALECT_MPC_IR_MPCATTRIBUTES_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"        // from @llvm-project
// IWYU pragma: end_keep

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/MPC/IR/MPCAttributes.h.inc"

#endif  // LIB_DIALECT_MPC_IR_MPCATTRIBUTES_H_
