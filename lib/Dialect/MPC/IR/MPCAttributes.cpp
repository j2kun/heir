#include "lib/Dialect/MPC/IR/MPCAttributes.h"

#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"             // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project

namespace mlir {
namespace heir {
namespace mpc {

namespace {

LogicalResult verifyKernelFitsOp(Operation* op, FlatSymbolRefAttr kernelRef,
                                 StringRef role,
                                 SymbolTableCollection& symbolTable) {
  StringRef kernelName = kernelRef.getValue();
  auto kernel = symbolTable.lookupNearestSymbolFrom<KernelOp>(op, kernelRef);
  if (!kernel) {
    return op->emitOpError()
           << role << " '@" << kernelName
           << "', which does not name an mpc.kernel in the enclosing module";
  }

  FunctionType kernelType = kernel.getFunctionType();
  if (kernelType.getNumInputs() != op->getNumOperands() ||
      kernelType.getNumResults() != op->getNumResults()) {
    InFlightDiagnostic diag = op->emitOpError()
                              << "has " << op->getNumOperands()
                              << " operand(s) and " << op->getNumResults()
                              << " result(s), but " << role << " kernel '@"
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

}  // namespace

// Checks that the kernel this attribute names exists and fits `op`, the
// operation the attribute is attached to. This runs as part of verifying the
// enclosing symbol table, after `op` and the kernel have been verified.
LogicalResult KernelAttr::verifySymbolUses(
    Operation* op, SymbolTableCollection& symbolTable) const {
  return verifyKernelFitsOp(op, getKernel(), "is pinned to", symbolTable);
}

Attribute KernelCandidatesAttr::parse(AsmParser& parser, Type) {
  if (parser.parseLess() || parser.parseLSquare()) return {};
  SmallVector<FlatSymbolRefAttr> kernels;
  if (failed(parser.parseOptionalRSquare())) {
    if (parser.parseCommaSeparatedList([&]() {
          FlatSymbolRefAttr sym;
          if (parser.parseAttribute(sym)) return failure();
          kernels.push_back(sym);
          return success();
        })) {
      return {};
    }
    if (parser.parseRSquare()) return {};
  }
  if (parser.parseGreater()) return {};
  return parser.getChecked<KernelCandidatesAttr>(
      parser.getContext(), ArrayRef<FlatSymbolRefAttr>(kernels));
}

void KernelCandidatesAttr::print(AsmPrinter& printer) const {
  printer << "<[";
  llvm::interleaveComma(getKernels(), printer,
                        [&](FlatSymbolRefAttr sym) { printer << sym; });
  printer << "]>";
}

LogicalResult KernelCandidatesAttr::verify(
    function_ref<InFlightDiagnostic()> emitError,
    ArrayRef<FlatSymbolRefAttr> kernels) {
  if (kernels.empty()) {
    return emitError()
           << "mpc.kernel_candidates requires at least one candidate kernel";
  }
  llvm::SmallDenseSet<FlatSymbolRefAttr> seen;
  for (FlatSymbolRefAttr kernel : kernels) {
    if (!seen.insert(kernel).second) {
      return emitError() << "duplicate candidate kernel '" << kernel
                         << "' in mpc.kernel_candidates";
    }
  }
  return success();
}

LogicalResult KernelCandidatesAttr::verifySymbolUses(
    Operation* op, SymbolTableCollection& symbolTable) const {
  for (FlatSymbolRefAttr kernelRef : getKernels()) {
    if (failed(verifyKernelFitsOp(op, kernelRef, "lists candidate",
                                  symbolTable))) {
      return failure();
    }
  }
  return success();
}

LogicalResult SchemeAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                 StringRef scheme) {
  if (scheme.empty()) {
    return emitError() << "mpc.scheme name must not be empty";
  }
  return success();
}

LogicalResult PartyAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                StringRef party) {
  if (party.empty()) {
    return emitError() << "mpc.party name must not be empty";
  }
  return success();
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
