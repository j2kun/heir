#include "lib/Target/ABY/ABYHeaderEmitter.h"

#include "lib/Analysis/SelectVariableNames/SelectVariableNames.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Target/ABY/ABYUtils.h"
#include "llvm/include/llvm/ADT/TypeSwitch.h"           // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace aby {

LogicalResult translateToABYHeader(Operation* op, llvm::raw_ostream& os,
                                   const ABYOptions& options) {
  if (failed(validateABYOptions(options, op->getLoc()))) return failure();
  SelectVariableNames variableNames(op);
  ABYHeaderEmitter emitter(os, &variableNames, options);
  return emitter.translate(*op);
}

ABYHeaderEmitter::ABYHeaderEmitter(raw_ostream& os,
                                   SelectVariableNames* variableNames,
                                   const ABYOptions& options)
    : os(os), variableNames(variableNames), options(options) {}

LogicalResult ABYHeaderEmitter::translate(Operation& op) {
  return llvm::TypeSwitch<Operation&, LogicalResult>(op)
      .Case<ModuleOp>([&](auto moduleOp) { return printOperation(moduleOp); })
      .Case<func::FuncOp>([&](auto funcOp) { return printOperation(funcOp); })
      .Case<mpc::KernelOp>([&](auto) { return success(); })
      .Default([&](Operation& unknownOp) {
        return unknownOp.emitOpError("unable to find printer for op");
      });
}

LogicalResult ABYHeaderEmitter::printOperation(ModuleOp moduleOp) {
  emitABYIncludes(os, /*isHeader=*/true);
  for (Operation& op : moduleOp) {
    if (failed(translate(op))) return failure();
  }
  return success();
}

LogicalResult ABYHeaderEmitter::printOperation(func::FuncOp funcOp) {
  auto mode = classifyFunction(funcOp);
  if (failed(mode)) return failure();
  if (failed(checkFunctionArithBitlen(funcOp))) return failure();
  if (failed(emitFunctionSignature(os, funcOp, *mode, *variableNames))) {
    return failure();
  }
  os << ";\n";
  return success();
}

}  // namespace aby
}  // namespace heir
}  // namespace mlir
