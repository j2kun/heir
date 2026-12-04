#include "lib/Target/ABY/ABYUtils.h"

#include <optional>
#include <string>

#include "lib/Analysis/SelectVariableNames/SelectVariableNames.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.h"
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/Support/FormatVariadic.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project

namespace mlir {
namespace heir {
namespace aby {

namespace {

bool isSupportedArithBitwidth(unsigned width) {
  return width == 8 || width == 16 || width == 32 || width == 64;
}

bool isSupportedYaoBitwidth(unsigned width) {
  return width == 1 || width == 8 || width == 16 || width == 32 || width == 64;
}

LogicalResult validateMPCType(mpc::MPCTypeInterface mpcType, Location loc) {
  auto intType = dyn_cast<IntegerType>(mpcType.getCleartextType());
  if (!intType || !intType.isSignless()) {
    return emitError(loc) << "ABY codegen only supports signless scalar "
                             "integer MPC types, got "
                          << mpcType;
  }
  unsigned width = intType.getWidth();
  if (isa<secret_sharing::AdditiveType>(mpcType)) {
    if (!isSupportedArithBitwidth(width)) {
      return emitError(loc)
             << "ABY arithmetic sharing only supports 8, 16, 32, or 64-bit "
                "integers, got "
             << mpcType;
    }
    return success();
  }
  if (isa<garbled_circuit::WiresType>(mpcType)) {
    if (!isSupportedYaoBitwidth(width)) {
      return emitError(loc)
             << "ABY Yao garbled circuits only support 1, 8, 16, 32, or "
                "64-bit integers in HEIR codegen, got "
             << mpcType;
    }
    return success();
  }
  return emitError(loc) << "unsupported MPC type for ABY codegen: " << mpcType;
}

}  // namespace

LogicalResult validateABYOptions(const ABYOptions& options, Location loc) {
  if (options.serverParty.empty() || options.clientParty.empty()) {
    return emitError(loc)
           << "ABY server and client party names must be non-empty";
  }
  if (options.serverParty == "all" || options.clientParty == "all") {
    return emitError(loc)
           << "ABY server and client party names cannot be 'all'";
  }
  if (options.serverParty == options.clientParty) {
    return emitError(loc) << "ABY server and client party names must be "
                             "distinct, both were '"
                          << options.serverParty << "'";
  }
  return success();
}

void emitABYIncludes(raw_indented_ostream& os, bool isHeader) {
  if (isHeader) {
    os << "#pragma once\n\n";
    os << "#include <cstdint>\n";
    os << "#include <tuple>\n";
  } else {
    os << "#include <cassert>\n";
    os << "#include <cstdint>\n";
    os << "#include <tuple>\n";
    os << "#include <vector>\n";
  }
  os << "#include \"abycore/aby/abyparty.h\"\n";
  os << "#include \"abycore/circuit/arithmeticcircuits.h\"\n";
  os << "#include \"abycore/circuit/booleancircuits.h\"\n";
  os << "#include \"abycore/circuit/share.h\"\n";
  os << "#include \"abycore/sharing/sharing.h\"\n\n";
}

FailureOr<std::string> convertType(Type type, Location loc) {
  if (auto mpcType = dyn_cast<mpc::MPCTypeInterface>(type)) {
    if (failed(validateMPCType(mpcType, loc))) return failure();
    return std::string("share*");
  }
  if (isa<IndexType>(type)) {
    return std::string("int64_t");
  }
  if (auto intType = dyn_cast<IntegerType>(type)) {
    if (!intType.isSignless()) {
      return emitError(loc)
             << "ABY codegen only supports signless integers, got " << type;
    }
    switch (intType.getWidth()) {
      case 1:
        return std::string("bool");
      case 8:
        return std::string("uint8_t");
      case 16:
        return std::string("uint16_t");
      case 32:
        return std::string("uint32_t");
      case 64:
        return std::string("uint64_t");
      default:
        return emitError(loc) << "unsupported integer bitwidth "
                              << intType.getWidth() << " for ABY codegen";
    }
  }
  return emitError(loc) << "unsupported type for ABY codegen: " << type;
}

FailureOr<std::string> convertSignedIntType(IntegerType intType, Location loc) {
  switch (intType.getWidth()) {
    case 8:
      return std::string("int8_t");
    case 16:
      return std::string("int16_t");
    case 32:
      return std::string("int32_t");
    case 64:
      return std::string("int64_t");
    default:
      return emitError(loc) << "unsupported signed integer bitwidth "
                            << intType.getWidth() << " for ABY codegen";
  }
}

FailureOr<std::string> convertReturnType(TypeRange resultTypes, Location loc) {
  if (resultTypes.empty()) {
    return std::string("void");
  }
  if (resultTypes.size() == 1) {
    return convertType(resultTypes[0], loc);
  }
  std::string result = "std::tuple<";
  for (auto [idx, type] : llvm::enumerate(resultTypes)) {
    if (idx > 0) result += ", ";
    auto tyStr = convertType(type, loc);
    if (failed(tyStr)) return failure();
    result += *tyStr;
  }
  result += ">";
  return result;
}

FailureOr<FunctionMode> classifyFunction(func::FuncOp funcOp) {
  bool hasMPCBoundary = false;
  for (Type argType : funcOp.getArgumentTypes()) {
    if (isa<mpc::MPCTypeInterface>(argType)) hasMPCBoundary = true;
  }
  for (Type resType : funcOp.getResultTypes()) {
    if (isa<mpc::MPCTypeInterface>(resType)) hasMPCBoundary = true;
  }

  bool hasPartyIO = false;
  bool hasMPCOps = false;
  funcOp.walk([&](Operation* op) {
    if (isa<mpc::InputOp, mpc::RevealOp>(op)) {
      hasPartyIO = true;
      hasMPCOps = true;
      return;
    }
    if (auto* dialect = op->getDialect()) {
      StringRef ns = dialect->getNamespace();
      if (ns == "mpc" || ns == "secret_sharing" || ns == "garbled_circuit") {
        hasMPCOps = true;
      }
    }
  });

  if (hasPartyIO && hasMPCBoundary) {
    return funcOp.emitError()
           << "function mixes mpc.input/mpc.reveal with secret share "
              "arguments or results; use cleartext boundaries for a 2PC entry "
              "point or share boundaries for a circuit subfunction";
  }
  if (hasPartyIO) {
    return FunctionMode::EntryPoint;
  }
  if (hasMPCBoundary || hasMPCOps) {
    return FunctionMode::CircuitOnly;
  }
  return FunctionMode::Plaintext;
}

FailureOr<std::optional<unsigned>> checkFunctionArithBitlen(
    func::FuncOp funcOp) {
  std::optional<unsigned> arithBitlen;

  auto checkType = [&](Type type, Location loc) -> LogicalResult {
    auto mpcType = dyn_cast<mpc::MPCTypeInterface>(type);
    if (!mpcType) return success();
    if (failed(validateMPCType(mpcType, loc))) return failure();
    if (auto addType = dyn_cast<secret_sharing::AdditiveType>(mpcType)) {
      unsigned width = cast<IntegerType>(addType.getCleartextType()).getWidth();
      if (!arithBitlen.has_value()) {
        arithBitlen = width;
      } else if (*arithBitlen != width) {
        return emitError(loc)
               << "ABY ArithmeticCircuit supports only one bitwidth per "
                  "ABYParty, but function uses both i"
               << *arithBitlen << " and i" << width << " additive shares";
      }
    }
    return success();
  };

  for (Type argType : funcOp.getArgumentTypes()) {
    if (failed(checkType(argType, funcOp.getLoc()))) return failure();
  }
  for (Type resType : funcOp.getResultTypes()) {
    if (failed(checkType(resType, funcOp.getLoc()))) return failure();
  }

  WalkResult walkRes = funcOp.walk([&](Operation* op) {
    for (Value res : op->getResults()) {
      if (failed(checkType(res.getType(), op->getLoc()))) {
        return WalkResult::interrupt();
      }
    }
    for (Region& region : op->getRegions()) {
      for (Block& block : region) {
        for (BlockArgument arg : block.getArguments()) {
          if (failed(checkType(arg.getType(), arg.getLoc()))) {
            return WalkResult::interrupt();
          }
        }
      }
    }
    return WalkResult::advance();
  });
  if (walkRes.wasInterrupted()) return failure();

  return arithBitlen;
}

FailureOr<std::string> resolvePartyRole(StringRef partyName,
                                        const ABYOptions& options, Location loc,
                                        bool allowAll) {
  if (partyName == options.serverParty) return std::string("SERVER");
  if (partyName == options.clientParty) return std::string("CLIENT");
  if (allowAll && partyName == "all") return std::string("ALL");
  return emitError(loc) << "unknown party '" << partyName
                        << "' for ABY codegen (expected '"
                        << options.serverParty << "', '" << options.clientParty
                        << "'" << (allowAll ? ", or 'all'" : "") << ")";
}

LogicalResult emitFunctionSignature(raw_indented_ostream& os,
                                    func::FuncOp funcOp, FunctionMode mode,
                                    const SelectVariableNames& variableNames) {
  auto retType = convertReturnType(funcOp.getResultTypes(), funcOp.getLoc());
  if (failed(retType)) return failure();

  os << *retType << " " << funcOp.getName() << "(";
  bool needComma = false;

  if (mode == FunctionMode::EntryPoint) {
    os << "ABYParty* party, e_role role";
    needComma = true;
  } else if (mode == FunctionMode::CircuitOnly) {
    os << "ArithmeticCircuit* ac, BooleanCircuit* yc, BooleanCircuit* bc";
    needComma = true;
  }

  if (funcOp.isDeclaration()) {
    for (auto [idx, argType] : llvm::enumerate(funcOp.getArgumentTypes())) {
      if (needComma) os << ", ";
      auto tyStr = convertType(argType, funcOp.getLoc());
      if (failed(tyStr)) return failure();
      os << *tyStr << " arg" << idx;
      needComma = true;
    }
  } else {
    for (BlockArgument arg : funcOp.getArguments()) {
      if (needComma) os << ", ";
      auto tyStr = convertType(arg.getType(), arg.getLoc());
      if (failed(tyStr)) return failure();
      os << *tyStr << " " << variableNames.getNameForValue(arg);
      needComma = true;
    }
  }

  os << ")";
  return success();
}

}  // namespace aby
}  // namespace heir
}  // namespace mlir
