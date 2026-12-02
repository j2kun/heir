#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"

#include "llvm/include/llvm/Support/Casting.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"         // from @llvm-project

// Generated definitions
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.cpp.inc"

namespace mlir {
namespace heir {
namespace mpc {

bool isRepresentationOf(Type representation, Type type) {
  if (representation == type) return true;
  auto mpcType = llvm::dyn_cast<MPCTypeInterface>(representation);
  return mpcType && mpcType.getCleartextType() == type;
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
