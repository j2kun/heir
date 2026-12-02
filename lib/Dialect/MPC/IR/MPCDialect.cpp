#include "lib/Dialect/MPC/IR/MPCDialect.h"

#include "llvm/include/llvm/Support/Casting.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project

// NOLINTBEGIN(misc-include-cleaner): Required to define MPCDialect,
// MPCAttributes, and MPCOps
#include "lib/Dialect/MPC/IR/MPCAttributes.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
// NOLINTEND(misc-include-cleaner)

// Generated definitions
#include "lib/Dialect/MPC/IR/MPCDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/MPC/IR/MPCAttributes.cpp.inc"

#define GET_OP_CLASSES
#include "lib/Dialect/MPC/IR/MPCOps.cpp.inc"

namespace mlir {
namespace heir {
namespace mpc {

void MPCDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "lib/Dialect/MPC/IR/MPCAttributes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "lib/Dialect/MPC/IR/MPCOps.cpp.inc"
      >();
}

// The `mpc.kernel` attribute name is reserved for #mpc.kernel attributes.
// Whether the kernel named by such an attribute exists and fits the operation
// is checked by KernelAttr::verifySymbolUses.
LogicalResult MPCDialect::verifyOperationAttribute(Operation* op,
                                                   NamedAttribute attribute) {
  if (attribute.getName().getValue() == kKernelAttrName &&
      !isa<KernelAttr>(attribute.getValue())) {
    return op->emitOpError()
           << "expects the '" << kKernelAttrName
           << "' attribute to be of the form #mpc.kernel<@kernel_name>, but "
              "found "
           << attribute.getValue();
  }
  return success();
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
