#ifndef LIB_TARGET_ABY_ABYHEADEREMITTER_H_
#define LIB_TARGET_ABY_ABYHEADEREMITTER_H_

#include "lib/Analysis/SelectVariableNames/SelectVariableNames.h"
#include "lib/Target/ABY/ABYUtils.h"
#include "llvm/include/llvm/Support/raw_ostream.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/Support/IndentedOstream.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace aby {

/// Translates the given operation into a C++ header declaring the functions
/// emitted by `translateToABY`.
LogicalResult translateToABYHeader(Operation* op, llvm::raw_ostream& os,
                                   const ABYOptions& options);

class ABYHeaderEmitter {
 public:
  ABYHeaderEmitter(raw_ostream& os, SelectVariableNames* variableNames,
                   const ABYOptions& options);

  LogicalResult translate(Operation& operation);

 private:
  raw_indented_ostream os;
  SelectVariableNames* variableNames;
  ABYOptions options;

  LogicalResult printOperation(ModuleOp op);
  LogicalResult printOperation(func::FuncOp op);
};

}  // namespace aby
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_ABY_ABYHEADEREMITTER_H_
