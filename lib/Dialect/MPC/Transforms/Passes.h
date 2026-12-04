#ifndef LIB_DIALECT_MPC_TRANSFORMS_PASSES_H_
#define LIB_DIALECT_MPC_TRANSFORMS_PASSES_H_

#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "lib/Dialect/MPC/Transforms/ImplementKernels.h"
#include "lib/Dialect/MPC/Transforms/Partition.h"

namespace mlir {
namespace heir {
namespace mpc {

#define GEN_PASS_REGISTRATION
#include "lib/Dialect/MPC/Transforms/Passes.h.inc"

}  // namespace mpc
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_MPC_TRANSFORMS_PASSES_H_
