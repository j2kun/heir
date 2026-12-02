#ifndef LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGOPS_H_
#define LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGOPS_H_

// NOLINTBEGIN(misc-include-cleaner): Required to define SecretSharingOps
#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.h"
#include "mlir/include/mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/InferTypeOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
// NOLINTEND(misc-include-cleaner)

#define GET_OP_CLASSES
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.h.inc"

#endif  // LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGOPS_H_
