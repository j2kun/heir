#include "lib/Dialect/MPC/IR/MPCDialect.h"

#include "llvm/include/llvm/ADT/StringRef.h"             // from @llvm-project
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

// The `mpc.kernel`, `mpc.kernel_candidates`, and `mpc.scheme` attribute names
// are reserved for their respective `#mpc.*` attributes and are mutually
// exclusive on an operation.
LogicalResult MPCDialect::verifyOperationAttribute(Operation* op,
                                                   NamedAttribute attribute) {
  StringRef name = attribute.getName().getValue();
  if (name == kKernelAttrName) {
    if (!isa<KernelAttr>(attribute.getValue())) {
      return op->emitOpError()
             << "expects the '" << kKernelAttrName
             << "' attribute to be of the form #mpc.kernel<@kernel_name>, but "
                "found "
             << attribute.getValue();
    }
    return success();
  }
  if (name == kKernelCandidatesAttrName) {
    if (!isa<KernelCandidatesAttr>(attribute.getValue())) {
      return op->emitOpError()
             << "expects the '" << kKernelCandidatesAttrName
             << "' attribute to be of the form "
                "#mpc.kernel_candidates<[@k0, ...]>, but found "
             << attribute.getValue();
    }
    if (op->hasAttr(kKernelAttrName)) {
      return op->emitOpError()
             << "cannot have both '" << kKernelAttrName << "' and '"
             << kKernelCandidatesAttrName << "' attributes";
    }
    return success();
  }
  if (name == kSchemeAttrName) {
    if (!isa<SchemeAttr>(attribute.getValue())) {
      return op->emitOpError()
             << "expects the '" << kSchemeAttrName
             << "' attribute to be of the form #mpc.scheme<\"...\">, but found "
             << attribute.getValue();
    }
    if (op->hasAttr(kKernelAttrName)) {
      return op->emitOpError()
             << "cannot have both '" << kSchemeAttrName << "' and '"
             << kKernelAttrName << "' attributes";
    }
    if (op->hasAttr(kKernelCandidatesAttrName)) {
      return op->emitOpError()
             << "cannot have both '" << kSchemeAttrName << "' and '"
             << kKernelCandidatesAttrName << "' attributes";
    }
    return success();
  }
  if (name == kPartyAttrName) {
    if (!isa<PartyAttr>(attribute.getValue())) {
      return op->emitOpError()
             << "expects the '" << kPartyAttrName
             << "' attribute to be of the form #mpc.party<\"...\">, but found "
             << attribute.getValue();
    }
    return success();
  }
  return success();
}

LogicalResult MPCDialect::verifyRegionArgAttribute(Operation* op,
                                                   unsigned regionIndex,
                                                   unsigned argIndex,
                                                   NamedAttribute attribute) {
  StringRef name = attribute.getName().getValue();
  if (name == kSchemeAttrName) {
    if (!isa<SchemeAttr>(attribute.getValue())) {
      return op->emitOpError()
             << "expects the '" << kSchemeAttrName
             << "' argument attribute to be of the form #mpc.scheme<\"...\">, "
                "but found "
             << attribute.getValue();
    }
    return success();
  }
  if (name == kPartyAttrName) {
    auto partyAttr = dyn_cast<PartyAttr>(attribute.getValue());
    if (!partyAttr) {
      return op->emitOpError()
             << "expects the '" << kPartyAttrName
             << "' argument attribute to be of the form #mpc.party<\"...\">, "
                "but found "
             << attribute.getValue();
    }
    if (partyAttr.getParty() == "all") {
      return op->emitOpError()
             << "does not allow '" << kPartyAttrName
             << "' = #mpc.party<\"all\"> on an input argument (omit the "
                "attribute for public inputs)";
    }
    return success();
  }
  if (name == kKernelAttrName || name == kKernelCandidatesAttrName) {
    return op->emitOpError()
           << "does not allow '" << name << "' as a region argument attribute";
  }
  return success();
}

LogicalResult MPCDialect::verifyRegionResultAttribute(
    Operation* op, unsigned regionIndex, unsigned resultIndex,
    NamedAttribute attribute) {
  StringRef name = attribute.getName().getValue();
  if (name == kSchemeAttrName) {
    if (!isa<SchemeAttr>(attribute.getValue())) {
      return op->emitOpError()
             << "expects the '" << kSchemeAttrName
             << "' result attribute to be of the form #mpc.scheme<\"...\">, "
                "but found "
             << attribute.getValue();
    }
    return success();
  }
  if (name == kPartyAttrName) {
    if (!isa<PartyAttr>(attribute.getValue())) {
      return op->emitOpError()
             << "expects the '" << kPartyAttrName
             << "' result attribute to be of the form #mpc.party<\"...\">, "
                "but found "
             << attribute.getValue();
    }
    return success();
  }
  if (name == kKernelAttrName || name == kKernelCandidatesAttrName) {
    return op->emitOpError()
           << "does not allow '" << name << "' as a region result attribute";
  }
  return success();
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
