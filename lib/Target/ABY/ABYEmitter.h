#ifndef LIB_TARGET_ABY_ABYEMITTER_H_
#define LIB_TARGET_ABY_ABYEMITTER_H_

#include <string>
#include <vector>

#include "lib/Analysis/SelectVariableNames/SelectVariableNames.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.h"
#include "lib/Target/ABY/ABYUtils.h"
#include "llvm/include/llvm/Support/raw_ostream.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"            // from @llvm-project
#include "mlir/include/mlir/Support/IndentedOstream.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace aby {

/// Translates the given operation to C++ code targeting the ABY 2PC framework.
LogicalResult translateToABY(Operation* op, llvm::raw_ostream& os,
                             const ABYOptions& options);

class ABYEmitter {
 public:
  ABYEmitter(raw_ostream& os, SelectVariableNames* variableNames,
             const ABYOptions& options);

  LogicalResult translate(Operation& operation);

 private:
  struct PendingReveal {
    Value result;
    std::string outShareName;
    std::string roleStr;
  };

  raw_indented_ostream os;
  SelectVariableNames* variableNames;
  ABYOptions options;

  FunctionMode currentFuncMode = FunctionMode::Plaintext;
  std::vector<PendingReveal> pendingReveals;
  unsigned tempCounter = 0;

  std::string nextTempName(StringRef prefix);
  void emitVarDeclPrefix(Value val, StringRef typeStr);
  LogicalResult emitAssignValues(ValueRange targets, ValueRange sources,
                                 Location loc);

  LogicalResult printOperation(ModuleOp op);
  LogicalResult printOperation(func::FuncOp op);
  LogicalResult printOperation(func::ReturnOp op);
  LogicalResult printOperation(func::CallOp op);

  // MPC dialect ops
  LogicalResult printOperation(mpc::InputOp op);
  LogicalResult printOperation(mpc::FromPublicOp op);
  LogicalResult printOperation(mpc::RevealOp op);
  LogicalResult printOperation(mpc::ConvertOp op);

  // SecretSharing dialect ops
  LogicalResult printOperation(secret_sharing::AddOp op);
  LogicalResult printOperation(secret_sharing::SubOp op);
  LogicalResult printOperation(secret_sharing::MulOp op);

  // GarbledCircuit dialect ops
  LogicalResult printOperation(garbled_circuit::AddOp op);
  LogicalResult printOperation(garbled_circuit::SubOp op);
  LogicalResult printOperation(garbled_circuit::MulOp op);
  LogicalResult printOperation(garbled_circuit::CmpOp op);
  LogicalResult printOperation(garbled_circuit::SelectOp op);

  // Public arith ops
  LogicalResult printOperation(arith::ConstantOp op);
  LogicalResult printOperation(arith::AddIOp op);
  LogicalResult printOperation(arith::SubIOp op);
  LogicalResult printOperation(arith::MulIOp op);
  LogicalResult printOperation(arith::CmpIOp op);
  LogicalResult printOperation(arith::SelectOp op);
  LogicalResult printOperation(arith::ExtUIOp op);
  LogicalResult printOperation(arith::ExtSIOp op);
  LogicalResult printOperation(arith::TruncIOp op);
  LogicalResult printOperation(arith::IndexCastOp op);
  LogicalResult printOperation(arith::IndexCastUIOp op);

  // Structured control flow
  LogicalResult printOperation(scf::ForOp op);
  LogicalResult printOperation(scf::IfOp op);
  LogicalResult printOperation(scf::WhileOp op);
  LogicalResult printOperation(scf::ConditionOp op);
  LogicalResult printOperation(scf::YieldOp op);
};

}  // namespace aby
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_ABY_ABYEMITTER_H_
