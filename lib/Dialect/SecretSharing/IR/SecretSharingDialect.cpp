#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.h"

#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"   // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project

// NOLINTBEGIN(misc-include-cleaner): Required to define SecretSharingDialect,
// SecretSharingTypes, and SecretSharingOps
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.h"
// NOLINTEND(misc-include-cleaner)

// Generated definitions
#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.cpp.inc"

#define GET_OP_CLASSES
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.cpp.inc"

namespace mlir {
namespace heir {
namespace secret_sharing {

void SecretSharingDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.cpp.inc"
      >();
}

LogicalResult AdditiveType::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError, Type cleartextType) {
  auto integerType = dyn_cast<IntegerType>(cleartextType);
  if (!integerType || !integerType.isSignless()) {
    return emitError() << "expected the cleartext type of an additive secret "
                          "sharing to be a signless integer type, but found "
                       << cleartextType;
  }
  return success();
}

}  // namespace secret_sharing
}  // namespace heir
}  // namespace mlir
