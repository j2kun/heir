#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"

#include "llvm/include/llvm/Support/Casting.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"         // from @llvm-project

// Generated definitions
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.cpp.inc"

namespace mlir {
namespace heir {
namespace mpc {

bool isRepresentationOf(Type representation, Type type) {
  if (representation == type) return true;
  if (auto mpcType = llvm::dyn_cast<MPCTypeInterface>(representation)) {
    return mpcType.getCleartextType() == type;
  }
  if (auto repTensor = llvm::dyn_cast<RankedTensorType>(representation)) {
    auto typeTensor = llvm::dyn_cast<RankedTensorType>(type);
    if (!typeTensor || repTensor.getShape() != typeTensor.getShape() ||
        repTensor.getEncoding() != typeTensor.getEncoding()) {
      return false;
    }
    return isRepresentationOf(repTensor.getElementType(),
                              typeTensor.getElementType());
  }
  return false;
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
