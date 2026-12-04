#ifndef LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGTYPES_H_
#define LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGTYPES_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/HEIRInterfaces.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.h"
#include "mlir/include/mlir/IR/OpImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_TYPEDEF_CLASSES
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.h.inc"

#endif  // LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGTYPES_H_
