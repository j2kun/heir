#ifndef LIB_DIALECT_MPC_TRANSFORMS_IMPLEMENTKERNELS_H_
#define LIB_DIALECT_MPC_TRANSFORMS_IMPLEMENTKERNELS_H_

// IWYU pragma: begin_keep
#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project
// IWYU pragma: end_keep

namespace mlir {
namespace heir {
namespace mpc {

#define GEN_PASS_DECL_MPCIMPLEMENTKERNELS
#include "lib/Dialect/MPC/Transforms/Passes.h.inc"

}  // namespace mpc
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_MPC_TRANSFORMS_IMPLEMENTKERNELS_H_
