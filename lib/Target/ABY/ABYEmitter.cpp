#include "lib/Target/ABY/ABYEmitter.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "lib/Analysis/SelectVariableNames/SelectVariableNames.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.h"
#include "lib/Target/ABY/ABYUtils.h"
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"           // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"           // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace aby {

namespace {

const char* circuitVarForMPCType(mpc::MPCTypeInterface mpcType) {
  if (isa<secret_sharing::AdditiveType>(mpcType)) return "ac";
  if (isa<garbled_circuit::WiresType>(mpcType)) return "yc";
  return nullptr;
}

unsigned getMPCCleartextBitwidth(mpc::MPCTypeInterface mpcType) {
  return cast<IntegerType>(mpcType.getCleartextType()).getWidth();
}

/// Returns true if `val` could correspond to an ABY `G_IN` gate at runtime.
/// ABY's `BooleanCircuit::PutY2BGate` asserts that its parent gate is not
/// `G_IN`, so a direct `Y -> A` conversion of an input gate must first be
/// neutralized with a free XOR against zero.
bool mayBeABYInputGate(Value val) {
  Operation* def = val.getDefiningOp();
  if (!def) return true;
  if (auto conv = dyn_cast<mpc::ConvertOp>(def)) {
    if (conv.getInput().getType() == conv.getOutput().getType()) {
      return mayBeABYInputGate(conv.getInput());
    }
    return false;
  }
  if (isa<garbled_circuit::AddOp, garbled_circuit::SubOp,
          garbled_circuit::MulOp, garbled_circuit::CmpOp,
          garbled_circuit::SelectOp, mpc::FromPublicOp>(def)) {
    return false;
  }
  return true;
}

bool isSignedCmpPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::sge:
      return true;
    default:
      return false;
  }
}

arith::CmpIPredicate toUnsignedCmpPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
    case arith::CmpIPredicate::slt:
      return arith::CmpIPredicate::ult;
    case arith::CmpIPredicate::sle:
      return arith::CmpIPredicate::ule;
    case arith::CmpIPredicate::sgt:
      return arith::CmpIPredicate::ugt;
    case arith::CmpIPredicate::sge:
      return arith::CmpIPredicate::uge;
    default:
      return pred;
  }
}

const char* cmpOperatorString(arith::CmpIPredicate pred) {
  switch (pred) {
    case arith::CmpIPredicate::eq:
      return "==";
    case arith::CmpIPredicate::ne:
      return "!=";
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::ult:
      return "<";
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ule:
      return "<=";
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::ugt:
      return ">";
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::uge:
      return ">=";
  }
  return nullptr;
}

}  // namespace

LogicalResult translateToABY(Operation* op, llvm::raw_ostream& os,
                             const ABYOptions& options) {
  if (failed(validateABYOptions(options, op->getLoc()))) return failure();
  SelectVariableNames variableNames(op);
  ABYEmitter emitter(os, &variableNames, options);
  return emitter.translate(*op);
}

ABYEmitter::ABYEmitter(raw_ostream& os, SelectVariableNames* variableNames,
                       const ABYOptions& options)
    : os(os), variableNames(variableNames), options(options) {}

std::string ABYEmitter::nextTempName(StringRef prefix) {
  return (prefix + "_" + std::to_string(tempCounter++)).str();
}

void ABYEmitter::emitVarDeclPrefix(Value val, StringRef typeStr) {
  if (val.use_empty()) {
    os << "[[maybe_unused]] ";
  }
  os << typeStr << " " << variableNames->getNameForValue(val) << " = ";
}

LogicalResult ABYEmitter::emitAssignValues(ValueRange targets,
                                           ValueRange sources, Location loc) {
  if (targets.size() != sources.size()) {
    return emitError(loc) << "mismatched number of yielded values ("
                          << sources.size() << " vs " << targets.size() << ")";
  }
  if (targets.empty()) return success();
  if (targets.size() == 1) {
    os << variableNames->getNameForValue(targets[0]) << " = "
       << variableNames->getNameForValue(sources[0]) << ";\n";
    return success();
  }
  // Simultaneous assignment via temporaries to avoid clobbering values that
  // are still read by later assignments (e.g. swapped iter_args).
  SmallVector<std::string> tmps;
  tmps.reserve(targets.size());
  for (auto [target, src] : llvm::zip(targets, sources)) {
    auto tyStr = convertType(target.getType(), loc);
    if (failed(tyStr)) return failure();
    std::string tmp = nextTempName("next");
    os << *tyStr << " " << tmp << " = " << variableNames->getNameForValue(src)
       << ";\n";
    tmps.push_back(std::move(tmp));
  }
  for (auto [target, tmp] : llvm::zip(targets, tmps)) {
    os << variableNames->getNameForValue(target) << " = " << tmp << ";\n";
  }
  return success();
}

LogicalResult ABYEmitter::translate(Operation& op) {
  return llvm::TypeSwitch<Operation&, LogicalResult>(op)
      .Case<ModuleOp>([&](auto op) { return printOperation(op); })
      .Case<func::FuncOp>([&](auto op) { return printOperation(op); })
      .Case<func::ReturnOp>([&](auto op) { return printOperation(op); })
      .Case<func::CallOp>([&](auto op) { return printOperation(op); })
      .Case<mpc::KernelOp>([&](auto) { return success(); })
      .Case<mpc::InputOp>([&](auto op) { return printOperation(op); })
      .Case<mpc::FromPublicOp>([&](auto op) { return printOperation(op); })
      .Case<mpc::RevealOp>([&](auto op) { return printOperation(op); })
      .Case<mpc::ConvertOp>([&](auto op) { return printOperation(op); })
      .Case<secret_sharing::AddOp>([&](auto op) { return printOperation(op); })
      .Case<secret_sharing::SubOp>([&](auto op) { return printOperation(op); })
      .Case<secret_sharing::MulOp>([&](auto op) { return printOperation(op); })
      .Case<garbled_circuit::AddOp>([&](auto op) { return printOperation(op); })
      .Case<garbled_circuit::SubOp>([&](auto op) { return printOperation(op); })
      .Case<garbled_circuit::MulOp>([&](auto op) { return printOperation(op); })
      .Case<garbled_circuit::CmpOp>([&](auto op) { return printOperation(op); })
      .Case<garbled_circuit::SelectOp>(
          [&](auto op) { return printOperation(op); })
      .Case<arith::ConstantOp>([&](auto op) { return printOperation(op); })
      .Case<arith::AddIOp>([&](auto op) { return printOperation(op); })
      .Case<arith::SubIOp>([&](auto op) { return printOperation(op); })
      .Case<arith::MulIOp>([&](auto op) { return printOperation(op); })
      .Case<arith::CmpIOp>([&](auto op) { return printOperation(op); })
      .Case<arith::SelectOp>([&](auto op) { return printOperation(op); })
      .Case<arith::ExtUIOp>([&](auto op) { return printOperation(op); })
      .Case<arith::ExtSIOp>([&](auto op) { return printOperation(op); })
      .Case<arith::TruncIOp>([&](auto op) { return printOperation(op); })
      .Case<arith::IndexCastOp>([&](auto op) { return printOperation(op); })
      .Case<arith::IndexCastUIOp>([&](auto op) { return printOperation(op); })
      .Case<scf::ForOp>([&](auto op) { return printOperation(op); })
      .Case<scf::IfOp>([&](auto op) { return printOperation(op); })
      .Case<scf::WhileOp>([&](auto op) { return printOperation(op); })
      .Case<scf::ConditionOp>([&](auto op) { return printOperation(op); })
      .Case<scf::YieldOp>([&](auto op) { return printOperation(op); })
      .Default([&](Operation& unknownOp) {
        return unknownOp.emitOpError("unsupported op for ABY codegen");
      });
}

LogicalResult ABYEmitter::printOperation(ModuleOp moduleOp) {
  emitABYIncludes(os, /*isHeader=*/false);
  for (Operation& op : moduleOp) {
    if (failed(translate(op))) return failure();
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(func::FuncOp funcOp) {
  auto mode = classifyFunction(funcOp);
  if (failed(mode)) return failure();
  auto arithBitlen = checkFunctionArithBitlen(funcOp);
  if (failed(arithBitlen)) return failure();

  if (funcOp.isDeclaration()) {
    if (failed(emitFunctionSignature(os, funcOp, *mode, *variableNames))) {
      return failure();
    }
    os << ";\n\n";
    return success();
  }

  if (funcOp.getBlocks().size() != 1) {
    return funcOp.emitError()
           << "ABY codegen only supports single-block functions (use "
              "structured SCF control flow)";
  }

  // Validate that any `mpc.reveal` ops are at the top level of the entry block
  // and only consumed by `func.return`, since ABY evaluates the entire circuit
  // once in `party->ExecCircuit()`.
  Block& entryBlock = funcOp.getBody().front();
  WalkResult revealCheck = funcOp.walk([&](mpc::RevealOp revealOp) {
    if (revealOp->getBlock() != &entryBlock) {
      revealOp.emitError()
          << "ABY codegen only supports mpc.reveal at the top level of a "
             "function (mid-circuit reveal inside control flow requires "
             "multi-phase execution)";
      return WalkResult::interrupt();
    }
    for (Operation* user : revealOp.getResult().getUsers()) {
      if (!isa<func::ReturnOp>(user)) {
        revealOp.emitError()
            << "ABY codegen only supports mpc.reveal consumed by func.return "
               "(mid-circuit reveal used by '"
            << user->getName() << "' requires multi-phase execution)";
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (revealCheck.wasInterrupted()) return failure();

  currentFuncMode = *mode;
  pendingReveals.clear();
  tempCounter = 0;

  if (failed(emitFunctionSignature(os, funcOp, *mode, *variableNames))) {
    return failure();
  }
  os << " {\n";
  os.indent();

  if (currentFuncMode == FunctionMode::EntryPoint) {
    os << "std::vector<Sharing*>& sharings = party->GetSharings();\n";
    os << "auto* ac = static_cast<ArithmeticCircuit*>("
          "sharings[S_ARITH]->GetCircuitBuildRoutine());\n";
    os << "auto* yc = static_cast<BooleanCircuit*>("
          "sharings[S_YAO]->GetCircuitBuildRoutine());\n";
    os << "auto* bc = static_cast<BooleanCircuit*>("
          "sharings[S_BOOL]->GetCircuitBuildRoutine());\n";
    os << "(void)role;\n";
    os << "(void)ac;\n";
    os << "(void)yc;\n";
    os << "(void)bc;\n";
  } else if (currentFuncMode == FunctionMode::CircuitOnly) {
    os << "(void)ac;\n";
    os << "(void)yc;\n";
    os << "(void)bc;\n";
  }

  if (arithBitlen->has_value()) {
    os << "assert(ac->GetShareBitLen() == " << **arithBitlen << ");\n";
  }

  for (Operation& innerOp : entryBlock) {
    if (failed(translate(innerOp))) return failure();
  }

  os.unindent();
  os << "}\n\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(func::ReturnOp returnOp) {
  if (currentFuncMode == FunctionMode::EntryPoint) {
    os << "party->ExecCircuit();\n";
    for (const PendingReveal& reveal : pendingReveals) {
      if (reveal.result.use_empty()) {
        os << "(void)" << reveal.outShareName << ";\n";
        continue;
      }
      auto tyStr = convertType(reveal.result.getType(), returnOp.getLoc());
      if (failed(tyStr)) return failure();
      auto intType = dyn_cast<IntegerType>(reveal.result.getType());
      if (!intType) {
        return returnOp.emitError()
               << "expected integer type for revealed value, got "
               << reveal.result.getType();
      }
      std::string extractExpr;
      if (intType.getWidth() == 1) {
        extractExpr = "static_cast<bool>(" + reveal.outShareName +
                      "->get_clear_value<uint8_t>() & 1)";
      } else {
        extractExpr =
            reveal.outShareName + "->get_clear_value<" + *tyStr + ">()";
      }

      os << *tyStr << " " << variableNames->getNameForValue(reveal.result)
         << " = ";
      if (reveal.roleStr == "ALL") {
        os << extractExpr << ";\n";
      } else {
        os << "(role == " << reveal.roleStr << ") ? " << extractExpr
           << " : static_cast<" << *tyStr << ">(0);\n";
      }
    }
  }

  if (returnOp.getNumOperands() == 0) {
    os << "return;\n";
    return success();
  }
  if (returnOp.getNumOperands() == 1) {
    os << "return " << variableNames->getNameForValue(returnOp.getOperand(0))
       << ";\n";
    return success();
  }
  os << "return std::make_tuple(";
  for (auto [idx, val] : llvm::enumerate(returnOp.getOperands())) {
    if (idx > 0) os << ", ";
    os << variableNames->getNameForValue(val);
  }
  os << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(func::CallOp callOp) {
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      callOp, callOp.getCalleeAttr());
  if (!callee) {
    return callOp.emitError()
           << "cannot resolve callee '" << callOp.getCallee() << "'";
  }
  auto calleeMode = classifyFunction(callee);
  if (failed(calleeMode)) return failure();
  if (*calleeMode == FunctionMode::EntryPoint) {
    return callOp.emitError()
           << "ABY codegen does not support calling 2PC entry-point function '"
           << callOp.getCallee() << "' from another function";
  }
  if (*calleeMode == FunctionMode::CircuitOnly &&
      currentFuncMode == FunctionMode::Plaintext) {
    return callOp.emitError()
           << "cannot call MPC circuit function '" << callOp.getCallee()
           << "' from a plaintext function";
  }

  if (callOp.getNumResults() == 1) {
    auto tyStr = convertType(callOp.getResult(0).getType(), callOp.getLoc());
    if (failed(tyStr)) return failure();
    emitVarDeclPrefix(callOp.getResult(0), *tyStr);
  } else if (callOp.getNumResults() > 1) {
    os << "auto [";
    for (auto [idx, res] : llvm::enumerate(callOp.getResults())) {
      if (idx > 0) os << ", ";
      os << variableNames->getNameForValue(res);
    }
    os << "] = ";
  }

  os << callOp.getCallee() << "(";
  bool needComma = false;
  if (*calleeMode == FunctionMode::CircuitOnly) {
    os << "ac, yc, bc";
    needComma = true;
  }
  for (Value arg : callOp.getOperands()) {
    if (needComma) os << ", ";
    os << variableNames->getNameForValue(arg);
    needComma = true;
  }
  os << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(mpc::InputOp op) {
  auto mpcType = cast<mpc::MPCTypeInterface>(op.getOutput().getType());
  auto tyStr = convertType(mpcType, op.getLoc());
  if (failed(tyStr)) return failure();
  auto roleStr = resolvePartyRole(op.getParty().getParty(), options,
                                  op.getLoc(), /*allowAll=*/false);
  if (failed(roleStr)) return failure();

  const char* circ = circuitVarForMPCType(mpcType);
  unsigned bitlen = getMPCCleartextBitwidth(mpcType);
  std::string inName = variableNames->getNameForValue(op.getInput());

  emitVarDeclPrefix(op.getOutput(), *tyStr);
  os << circ << "->PutINGate(";
  if (bitlen == 1) {
    os << "static_cast<uint8_t>(" << inName << ")";
  } else {
    os << inName;
  }
  os << ", " << bitlen << ", " << *roleStr << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(mpc::FromPublicOp op) {
  auto mpcType = cast<mpc::MPCTypeInterface>(op.getOutput().getType());
  auto tyStr = convertType(mpcType, op.getLoc());
  if (failed(tyStr)) return failure();

  const char* circ = circuitVarForMPCType(mpcType);
  unsigned bitlen = getMPCCleartextBitwidth(mpcType);
  std::string inName = variableNames->getNameForValue(op.getInput());

  emitVarDeclPrefix(op.getOutput(), *tyStr);
  os << circ << "->PutCONSGate(static_cast<uint64_t>(" << inName << "), "
     << bitlen << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(mpc::RevealOp op) {
  auto mpcType = cast<mpc::MPCTypeInterface>(op.getInput().getType());
  if (failed(convertType(mpcType, op.getLoc()))) return failure();
  if (failed(convertType(op.getOutput().getType(), op.getLoc()))) {
    return failure();
  }
  auto roleStr = resolvePartyRole(op.getParty().getParty(), options,
                                  op.getLoc(), /*allowAll=*/true);
  if (failed(roleStr)) return failure();

  const char* circ = circuitVarForMPCType(mpcType);
  std::string outShareName =
      "out_share_" + variableNames->getNameForValue(op.getOutput());
  os << "share* " << outShareName << " = " << circ << "->PutOUTGate("
     << variableNames->getNameForValue(op.getInput()) << ", " << *roleStr
     << ");\n";

  pendingReveals.push_back(
      PendingReveal{op.getOutput(), std::move(outShareName), *roleStr});
  return success();
}

LogicalResult ABYEmitter::printOperation(mpc::ConvertOp op) {
  auto srcType = cast<mpc::MPCTypeInterface>(op.getInput().getType());
  auto dstType = cast<mpc::MPCTypeInterface>(op.getOutput().getType());
  if (failed(convertType(srcType, op.getLoc()))) return failure();
  auto dstTyStr = convertType(dstType, op.getLoc());
  if (failed(dstTyStr)) return failure();

  std::string inName = variableNames->getNameForValue(op.getInput());

  if (srcType == dstType) {
    emitVarDeclPrefix(op.getOutput(), *dstTyStr);
    os << inName << ";\n";
    return success();
  }

  if (isa<secret_sharing::AdditiveType>(srcType) &&
      isa<garbled_circuit::WiresType>(dstType)) {
    emitVarDeclPrefix(op.getOutput(), *dstTyStr);
    os << "yc->PutA2YGate(" << inName << ");\n";
    return success();
  }

  if (isa<garbled_circuit::WiresType>(srcType) &&
      isa<secret_sharing::AdditiveType>(dstType)) {
    std::string yaoInput = inName;
    if (mayBeABYInputGate(op.getInput())) {
      unsigned bitlen = getMPCCleartextBitwidth(srcType);
      std::string guarded = nextTempName("y2a_in");
      os << "share* " << guarded << " = yc->PutXORGate(" << inName
         << ", yc->PutCONSGate(static_cast<uint64_t>(0), " << bitlen << "));\n";
      yaoInput = guarded;
    }
    emitVarDeclPrefix(op.getOutput(), *dstTyStr);
    os << "ac->PutY2AGate(" << yaoInput << ", bc);\n";
    return success();
  }

  return op.emitError() << "unsupported MPC conversion for ABY codegen: "
                        << srcType << " to " << dstType;
}

LogicalResult ABYEmitter::printOperation(secret_sharing::AddOp op) {
  auto tyStr = convertType(op.getOutput().getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  emitVarDeclPrefix(op.getOutput(), *tyStr);
  os << "ac->PutADDGate(" << variableNames->getNameForValue(op.getLhs()) << ", "
     << variableNames->getNameForValue(op.getRhs()) << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(secret_sharing::SubOp op) {
  auto tyStr = convertType(op.getOutput().getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  emitVarDeclPrefix(op.getOutput(), *tyStr);
  os << "ac->PutSUBGate(" << variableNames->getNameForValue(op.getLhs()) << ", "
     << variableNames->getNameForValue(op.getRhs()) << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(secret_sharing::MulOp op) {
  auto tyStr = convertType(op.getOutput().getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  emitVarDeclPrefix(op.getOutput(), *tyStr);
  os << "ac->PutMULGate(" << variableNames->getNameForValue(op.getLhs()) << ", "
     << variableNames->getNameForValue(op.getRhs()) << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(garbled_circuit::AddOp op) {
  auto mpcType = cast<mpc::MPCTypeInterface>(op.getOutput().getType());
  auto tyStr = convertType(mpcType, op.getLoc());
  if (failed(tyStr)) return failure();
  unsigned bitlen = getMPCCleartextBitwidth(mpcType);
  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());

  emitVarDeclPrefix(op.getOutput(), *tyStr);
  if (bitlen == 32) {
    os << "yc->PutADDGate(" << lhs << ", " << rhs << ");\n";
  } else if (bitlen == 1) {
    os << "yc->PutXORGate(" << lhs << ", " << rhs << ");\n";
  } else {
    os << "new boolshare(yc->PutAddGate(" << lhs << "->get_wires(), " << rhs
       << "->get_wires(), false), yc);\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(garbled_circuit::SubOp op) {
  auto mpcType = cast<mpc::MPCTypeInterface>(op.getOutput().getType());
  auto tyStr = convertType(mpcType, op.getLoc());
  if (failed(tyStr)) return failure();
  unsigned bitlen = getMPCCleartextBitwidth(mpcType);
  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());

  emitVarDeclPrefix(op.getOutput(), *tyStr);
  if (bitlen == 32) {
    os << "yc->PutSUBGate(" << lhs << ", " << rhs << ");\n";
  } else if (bitlen == 1) {
    os << "yc->PutXORGate(" << lhs << ", " << rhs << ");\n";
  } else {
    os << "new boolshare(yc->PutSUBGate(" << lhs << "->get_wires(), " << rhs
       << "->get_wires(), " << bitlen << "), yc);\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(garbled_circuit::MulOp op) {
  auto mpcType = cast<mpc::MPCTypeInterface>(op.getOutput().getType());
  auto tyStr = convertType(mpcType, op.getLoc());
  if (failed(tyStr)) return failure();
  unsigned bitlen = getMPCCleartextBitwidth(mpcType);
  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());

  emitVarDeclPrefix(op.getOutput(), *tyStr);
  if (bitlen == 32) {
    os << "yc->PutMULGate(" << lhs << ", " << rhs << ");\n";
  } else if (bitlen == 1) {
    os << "yc->PutANDGate(" << lhs << ", " << rhs << ");\n";
  } else {
    os << "new boolshare(yc->PutMulGate(" << lhs << "->get_wires(), " << rhs
       << "->get_wires(), " << bitlen << "), yc);\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(garbled_circuit::CmpOp op) {
  auto inType = cast<mpc::MPCTypeInterface>(op.getLhs().getType());
  if (failed(convertType(inType, op.getLoc()))) return failure();
  auto outTyStr = convertType(op.getOutput().getType(), op.getLoc());
  if (failed(outTyStr)) return failure();

  unsigned bitlen = getMPCCleartextBitwidth(inType);
  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());
  arith::CmpIPredicate pred = op.getPredicate();

  if (isSignedCmpPredicate(pred)) {
    uint64_t signBit = uint64_t{1} << (bitlen - 1);
    std::string maskVar = nextTempName("sign_mask");
    std::string lhsSigned = nextTempName("lhs_s");
    std::string rhsSigned = nextTempName("rhs_s");
    os << "share* " << maskVar << " = yc->PutCONSGate(static_cast<uint64_t>("
       << signBit << "ULL), " << bitlen << ");\n";
    os << "share* " << lhsSigned << " = yc->PutXORGate(" << lhs << ", "
       << maskVar << ");\n";
    os << "share* " << rhsSigned << " = yc->PutXORGate(" << rhs << ", "
       << maskVar << ");\n";
    lhs = lhsSigned;
    rhs = rhsSigned;
    pred = toUnsignedCmpPredicate(pred);
  }

  emitVarDeclPrefix(op.getOutput(), *outTyStr);
  switch (pred) {
    case arith::CmpIPredicate::eq:
      os << "yc->PutEQGate(" << lhs << ", " << rhs << ");\n";
      return success();
    case arith::CmpIPredicate::ne:
      os << "yc->PutINVGate(yc->PutEQGate(" << lhs << ", " << rhs << "));\n";
      return success();
    case arith::CmpIPredicate::ugt:
      os << "yc->PutGTGate(" << lhs << ", " << rhs << ");\n";
      return success();
    case arith::CmpIPredicate::ult:
      os << "yc->PutGTGate(" << rhs << ", " << lhs << ");\n";
      return success();
    case arith::CmpIPredicate::uge:
      os << "yc->PutINVGate(yc->PutGTGate(" << rhs << ", " << lhs << "));\n";
      return success();
    case arith::CmpIPredicate::ule:
      os << "yc->PutINVGate(yc->PutGTGate(" << lhs << ", " << rhs << "));\n";
      return success();
    default:
      return op.emitError() << "unexpected comparison predicate";
  }
}

LogicalResult ABYEmitter::printOperation(garbled_circuit::SelectOp op) {
  auto tyStr = convertType(op.getOutput().getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  // ABY PutMUXGate(ina, inb, sel) returns (sel == 1 ? ina : inb).
  emitVarDeclPrefix(op.getOutput(), *tyStr);
  os << "yc->PutMUXGate(" << variableNames->getNameForValue(op.getTrueValue())
     << ", " << variableNames->getNameForValue(op.getFalseValue()) << ", "
     << variableNames->getNameForValue(op.getCondition()) << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::ConstantOp op) {
  auto tyStr = convertType(op.getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  auto intAttr = dyn_cast<IntegerAttr>(op.getValue());
  if (!intAttr) {
    return op.emitError()
           << "ABY codegen only supports integer/index constants, got "
           << op.getValue();
  }

  emitVarDeclPrefix(op.getResult(), *tyStr);
  if (isa<IndexType>(op.getType())) {
    int64_t val = intAttr.getValue().getSExtValue();
    if (val == std::numeric_limits<int64_t>::min()) {
      os << "(-9223372036854775807LL - 1);\n";
    } else {
      os << val << "LL;\n";
    }
    return success();
  }
  auto intType = cast<IntegerType>(op.getType());
  if (intType.getWidth() == 1) {
    os << (intAttr.getValue().getBoolValue() ? "true" : "false") << ";\n";
    return success();
  }
  os << "static_cast<" << *tyStr << ">(" << intAttr.getValue().getZExtValue()
     << "ULL);\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::AddIOp op) {
  auto tyStr = convertType(op.getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());
  emitVarDeclPrefix(op.getResult(), *tyStr);
  if (op.getType().isInteger(1)) {
    os << "(" << lhs << " != " << rhs << ");\n";
  } else {
    os << "static_cast<" << *tyStr << ">(" << lhs << " + " << rhs << ");\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::SubIOp op) {
  auto tyStr = convertType(op.getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());
  emitVarDeclPrefix(op.getResult(), *tyStr);
  if (op.getType().isInteger(1)) {
    os << "(" << lhs << " != " << rhs << ");\n";
  } else {
    os << "static_cast<" << *tyStr << ">(" << lhs << " - " << rhs << ");\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::MulIOp op) {
  auto tyStr = convertType(op.getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());
  emitVarDeclPrefix(op.getResult(), *tyStr);
  if (op.getType().isInteger(1)) {
    os << "(" << lhs << " && " << rhs << ");\n";
  } else {
    os << "static_cast<" << *tyStr << ">(" << lhs << " * " << rhs << ");\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::CmpIOp op) {
  Type operandType = op.getLhs().getType();
  if (failed(convertType(operandType, op.getLoc()))) return failure();
  auto outTyStr = convertType(op.getType(), op.getLoc());
  if (failed(outTyStr)) return failure();

  std::string lhs = variableNames->getNameForValue(op.getLhs());
  std::string rhs = variableNames->getNameForValue(op.getRhs());
  arith::CmpIPredicate pred = op.getPredicate();
  const char* cmpOp = cmpOperatorString(pred);

  emitVarDeclPrefix(op.getResult(), *outTyStr);
  if (pred == arith::CmpIPredicate::eq || pred == arith::CmpIPredicate::ne) {
    os << "(" << lhs << " " << cmpOp << " " << rhs << ");\n";
    return success();
  }
  if (isSignedCmpPredicate(pred)) {
    if (isa<IndexType>(operandType)) {
      os << "(" << lhs << " " << cmpOp << " " << rhs << ");\n";
      return success();
    }
    auto intType = cast<IntegerType>(operandType);
    if (intType.getWidth() == 1) {
      os << "((-static_cast<int>(" << lhs << ")) " << cmpOp
         << " (-static_cast<int>(" << rhs << ")));\n";
      return success();
    }
    auto signedTy = convertSignedIntType(intType, op.getLoc());
    if (failed(signedTy)) return failure();
    os << "(static_cast<" << *signedTy << ">(" << lhs << ") " << cmpOp
       << " static_cast<" << *signedTy << ">(" << rhs << "));\n";
    return success();
  }
  // Unsigned comparison.
  if (isa<IndexType>(operandType)) {
    os << "(static_cast<uint64_t>(" << lhs << ") " << cmpOp
       << " static_cast<uint64_t>(" << rhs << "));\n";
    return success();
  }
  os << "(" << lhs << " " << cmpOp << " " << rhs << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::SelectOp op) {
  auto tyStr = convertType(op.getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  emitVarDeclPrefix(op.getResult(), *tyStr);
  os << variableNames->getNameForValue(op.getCondition()) << " ? "
     << variableNames->getNameForValue(op.getTrueValue()) << " : "
     << variableNames->getNameForValue(op.getFalseValue()) << ";\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::ExtUIOp op) {
  auto tyStr = convertType(op.getType(), op.getLoc());
  if (failed(tyStr)) return failure();
  emitVarDeclPrefix(op.getResult(), *tyStr);
  os << "static_cast<" << *tyStr << ">("
     << variableNames->getNameForValue(op.getIn()) << ");\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::ExtSIOp op) {
  auto dstIntType = dyn_cast<IntegerType>(op.getType());
  auto srcIntType = dyn_cast<IntegerType>(op.getIn().getType());
  if (!dstIntType || !srcIntType) {
    return op.emitError()
           << "ABY codegen only supports scalar integer arith.extsi";
  }
  auto dstTyStr = convertType(dstIntType, op.getLoc());
  if (failed(dstTyStr)) return failure();
  std::string inName = variableNames->getNameForValue(op.getIn());

  emitVarDeclPrefix(op.getResult(), *dstTyStr);
  if (srcIntType.getWidth() == 1) {
    os << "(" << inName << " ? static_cast<" << *dstTyStr
       << ">(-1) : static_cast<" << *dstTyStr << ">(0));\n";
    return success();
  }
  auto srcSigned = convertSignedIntType(srcIntType, op.getLoc());
  auto dstSigned = convertSignedIntType(dstIntType, op.getLoc());
  if (failed(srcSigned) || failed(dstSigned)) return failure();
  os << "static_cast<" << *dstTyStr << ">(static_cast<" << *dstSigned
     << ">(static_cast<" << *srcSigned << ">(" << inName << ")));\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::TruncIOp op) {
  auto dstIntType = dyn_cast<IntegerType>(op.getType());
  if (!dstIntType) {
    return op.emitError()
           << "ABY codegen only supports scalar integer arith.trunci";
  }
  auto dstTyStr = convertType(dstIntType, op.getLoc());
  if (failed(dstTyStr)) return failure();
  std::string inName = variableNames->getNameForValue(op.getIn());

  emitVarDeclPrefix(op.getResult(), *dstTyStr);
  if (dstIntType.getWidth() == 1) {
    os << "static_cast<bool>(" << inName << " & 1);\n";
  } else {
    os << "static_cast<" << *dstTyStr << ">(" << inName << ");\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::IndexCastOp op) {
  auto dstTyStr = convertType(op.getType(), op.getLoc());
  if (failed(dstTyStr)) return failure();
  std::string inName = variableNames->getNameForValue(op.getIn());

  emitVarDeclPrefix(op.getResult(), *dstTyStr);
  if (isa<IndexType>(op.getType())) {
    auto srcInt = cast<IntegerType>(op.getIn().getType());
    if (srcInt.getWidth() == 1) {
      os << "(" << inName << " ? -1LL : 0LL);\n";
    } else {
      auto srcSigned = convertSignedIntType(srcInt, op.getLoc());
      if (failed(srcSigned)) return failure();
      os << "static_cast<int64_t>(static_cast<" << *srcSigned << ">(" << inName
         << "));\n";
    }
    return success();
  }
  auto dstInt = cast<IntegerType>(op.getType());
  if (dstInt.getWidth() == 1) {
    os << "static_cast<bool>(" << inName << " & 1);\n";
  } else {
    os << "static_cast<" << *dstTyStr << ">(" << inName << ");\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(arith::IndexCastUIOp op) {
  auto dstTyStr = convertType(op.getType(), op.getLoc());
  if (failed(dstTyStr)) return failure();
  std::string inName = variableNames->getNameForValue(op.getIn());

  emitVarDeclPrefix(op.getResult(), *dstTyStr);
  if (op.getType().isInteger(1)) {
    os << "static_cast<bool>(" << inName << " & 1);\n";
  } else {
    os << "static_cast<" << *dstTyStr << ">(" << inName << ");\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(scf::ForOp op) {
  auto ivTyStr = convertType(op.getInductionVar().getType(), op.getLoc());
  if (failed(ivTyStr)) return failure();

  for (auto [iterArg, initVal] :
       llvm::zip(op.getRegionIterArgs(), op.getInitArgs())) {
    auto tyStr = convertType(iterArg.getType(), op.getLoc());
    if (failed(tyStr)) return failure();
    os << *tyStr << " " << variableNames->getNameForValue(iterArg) << " = "
       << variableNames->getNameForValue(initVal) << ";\n";
  }

  std::string ivName = variableNames->getNameForValue(op.getInductionVar());
  os << "for (" << *ivTyStr << " " << ivName << " = "
     << variableNames->getNameForValue(op.getLowerBound()) << "; " << ivName
     << " < " << variableNames->getNameForValue(op.getUpperBound()) << "; "
     << ivName << " += " << variableNames->getNameForValue(op.getStep())
     << ") {\n";
  os.indent();
  for (Operation& innerOp : op.getBody()->getOperations()) {
    if (failed(translate(innerOp))) return failure();
  }
  os.unindent();
  os << "}\n";

  for (auto [res, iterArg] :
       llvm::zip(op.getResults(), op.getRegionIterArgs())) {
    auto tyStr = convertType(res.getType(), op.getLoc());
    if (failed(tyStr)) return failure();
    emitVarDeclPrefix(res, *tyStr);
    os << variableNames->getNameForValue(iterArg) << ";\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(scf::IfOp op) {
  for (Value res : op.getResults()) {
    auto tyStr = convertType(res.getType(), op.getLoc());
    if (failed(tyStr)) return failure();
    if (res.use_empty()) os << "[[maybe_unused]] ";
    os << *tyStr << " " << variableNames->getNameForValue(res) << "{};\n";
  }

  os << "if (" << variableNames->getNameForValue(op.getCondition()) << ") {\n";
  os.indent();
  for (Operation& innerOp : op.getThenRegion().front()) {
    if (failed(translate(innerOp))) return failure();
  }
  os.unindent();

  if (!op.getElseRegion().empty()) {
    os << "} else {\n";
    os.indent();
    for (Operation& innerOp : op.getElseRegion().front()) {
      if (failed(translate(innerOp))) return failure();
    }
    os.unindent();
  }
  os << "}\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(scf::WhileOp op) {
  for (auto [beforeArg, initVal] :
       llvm::zip(op.getBeforeArguments(), op.getInits())) {
    auto tyStr = convertType(beforeArg.getType(), op.getLoc());
    if (failed(tyStr)) return failure();
    os << *tyStr << " " << variableNames->getNameForValue(beforeArg) << " = "
       << variableNames->getNameForValue(initVal) << ";\n";
  }
  for (Value res : op.getResults()) {
    auto tyStr = convertType(res.getType(), op.getLoc());
    if (failed(tyStr)) return failure();
    if (res.use_empty()) os << "[[maybe_unused]] ";
    os << *tyStr << " " << variableNames->getNameForValue(res) << "{};\n";
  }

  os << "while (true) {\n";
  os.indent();
  for (Operation& innerOp : op.getBefore().front()) {
    if (failed(translate(innerOp))) return failure();
  }
  for (Operation& innerOp : op.getAfter().front()) {
    if (failed(translate(innerOp))) return failure();
  }
  os.unindent();
  os << "}\n";
  return success();
}

LogicalResult ABYEmitter::printOperation(scf::ConditionOp op) {
  auto whileOp = dyn_cast<scf::WhileOp>(op->getParentOp());
  if (!whileOp) {
    return op.emitError() << "expected scf.condition inside scf.while";
  }
  os << "if (!(" << variableNames->getNameForValue(op.getCondition())
     << ")) {\n";
  os.indent();
  for (auto [res, arg] : llvm::zip(whileOp.getResults(), op.getArgs())) {
    os << variableNames->getNameForValue(res) << " = "
       << variableNames->getNameForValue(arg) << ";\n";
  }
  os << "break;\n";
  os.unindent();
  os << "}\n";

  for (auto [afterArg, arg] :
       llvm::zip(whileOp.getAfterArguments(), op.getArgs())) {
    auto tyStr = convertType(afterArg.getType(), op.getLoc());
    if (failed(tyStr)) return failure();
    emitVarDeclPrefix(afterArg, *tyStr);
    os << variableNames->getNameForValue(arg) << ";\n";
  }
  return success();
}

LogicalResult ABYEmitter::printOperation(scf::YieldOp op) {
  Operation* parent = op->getParentOp();
  if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
    return emitAssignValues(forOp.getRegionIterArgs(), op.getOperands(),
                            op.getLoc());
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
    return emitAssignValues(ifOp.getResults(), op.getOperands(), op.getLoc());
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
    return emitAssignValues(whileOp.getBeforeArguments(), op.getOperands(),
                            op.getLoc());
  }
  return op.emitError() << "unsupported scf.yield parent '" << parent->getName()
                        << "'";
}

}  // namespace aby
}  // namespace heir
}  // namespace mlir
