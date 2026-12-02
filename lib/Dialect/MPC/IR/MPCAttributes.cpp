#include "lib/Dialect/MPC/IR/MPCAttributes.h"

#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "llvm/include/llvm/ADT/STLExtras.h"          // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"   // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"           // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"         // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace mpc {

// Checks that the kernel this attribute names exists and fits `op`, the
// operation the attribute is attached to. This runs as part of verifying the
// enclosing symbol table, after `op` and the kernel have been verified.
LogicalResult KernelAttr::verifySymbolUses(
    Operation* op, SymbolTableCollection& symbolTable) const {
  StringRef kernelName = getKernel().getValue();
  auto kernel = symbolTable.lookupNearestSymbolFrom<KernelOp>(op, getKernel());
  if (!kernel) {
    return op->emitOpError()
           << "is pinned to '@" << kernelName
           << "', which does not name an mpc.kernel in the enclosing module";
  }

  FunctionType kernelType = kernel.getFunctionType();
  if (kernelType.getNumInputs() != op->getNumOperands() ||
      kernelType.getNumResults() != op->getNumResults()) {
    InFlightDiagnostic diag = op->emitOpError()
                              << "has " << op->getNumOperands()
                              << " operand(s) and " << op->getNumResults()
                              << " result(s), but is pinned to kernel '@"
                              << kernelName << "' of type " << kernelType;
    diag.attachNote(kernel->getLoc()) << "kernel defined here";
    return diag;
  }

  for (auto [index, type, representation] :
       llvm::enumerate(op->getOperandTypes(), kernelType.getInputs())) {
    if (isRepresentationOf(representation, type)) continue;
    InFlightDiagnostic diag =
        op->emitOpError()
        << "has operand #" << index << " of type " << type << ", but kernel '@"
        << kernelName << "' takes its argument #" << index << " as "
        << representation
        << ", which is neither that type nor an MPC type representing it";
    diag.attachNote(kernel->getLoc()) << "kernel defined here";
    return diag;
  }

  for (auto [index, type, representation] :
       llvm::enumerate(op->getResultTypes(), kernelType.getResults())) {
    if (isRepresentationOf(representation, type)) continue;
    InFlightDiagnostic diag =
        op->emitOpError()
        << "has result #" << index << " of type " << type << ", but kernel '@"
        << kernelName << "' returns its result #" << index << " as "
        << representation
        << ", which is neither that type nor an MPC type representing it";
    diag.attachNote(kernel->getLoc()) << "kernel defined here";
    return diag;
  }

  return success();
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
