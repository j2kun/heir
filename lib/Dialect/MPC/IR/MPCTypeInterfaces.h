#ifndef LIB_DIALECT_MPC_IR_MPCTYPEINTERFACES_H_
#define LIB_DIALECT_MPC_IR_MPCTYPEINTERFACES_H_

// IWYU pragma: begin_keep
#include "mlir/include/mlir/IR/Types.h"  // from @llvm-project
// IWYU pragma: end_keep

#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h.inc"

namespace mlir {
namespace heir {
namespace mpc {

// Returns true if a value of type `type` may be handed to (or received from) a
// kernel that declares the corresponding argument (or result) as
// `representation`. This holds when the two types are identical, which covers
// public values and values already in the right representation, or when
// `representation` is an MPC type whose cleartext type is `type`.
bool isRepresentationOf(Type representation, Type type);

}  // namespace mpc
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_MPC_IR_MPCTYPEINTERFACES_H_
