#include "lib/Dialect/MPC/Transforms/ImplementKernels.h"

#include <functional>
#include <optional>
#include <utility>

#include "lib/Analysis/MPCPartitionAnalysis/MPCSchemes.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
#include "lib/Dialect/MPC/IR/MPCAttributes.h"
#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "lib/Dialect/Secret/IR/SecretDialect.h"
#include "lib/Dialect/Secret/IR/SecretOps.h"
#include "lib/Dialect/Secret/IR/SecretTypes.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/EquivalenceClasses.h"   // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"           // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"          // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"                // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"              // from @llvm-project
#include "mlir/include/mlir/Interfaces/ControlFlowInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

#define DEBUG_TYPE "mpc-implement-kernels"

namespace mlir {
namespace heir {
namespace mpc {

#define GEN_PASS_DEF_MPCIMPLEMENTKERNELS
#include "lib/Dialect/MPC/Transforms/Passes.h.inc"

namespace {

bool isRegionBranchTerminatorOfParent(Operation* op) {
  Operation* parent = op->getParentOp();
  return isa<RegionBranchTerminatorOpInterface>(op) && parent &&
         isa<RegionBranchOpInterface>(parent);
}

bool isSignlessScalarInteger(Type type) {
  auto intTy = dyn_cast<IntegerType>(type);
  return intTy && intTy.isSignless();
}

bool functionNeedsLowering(func::FuncOp funcOp) {
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    if (funcOp.getArgAttr(idx, MPCDialect::kSchemeAttrName) ||
        funcOp.getArgAttr(idx, secret::SecretDialect::kArgSecretAttrName) ||
        isa<secret::SecretType>(arg.getType())) {
      return true;
    }
  }
  for (unsigned resIdx = 0; resIdx < funcOp.getNumResults(); ++resIdx) {
    if (funcOp.getResultAttr(resIdx, MPCDialect::kSchemeAttrName) ||
        funcOp.getResultAttr(resIdx,
                             secret::SecretDialect::kArgSecretAttrName) ||
        isa<secret::SecretType>(funcOp.getResultTypes()[resIdx])) {
      return true;
    }
  }
  bool found = false;
  funcOp.walk([&](Operation* op) {
    if (isa<secret::GenericOp, ConvertSchemeOp>(op) ||
        op->hasAttr(MPCDialect::kKernelAttrName) ||
        op->hasAttr(MPCDialect::kKernelCandidatesAttrName) ||
        op->hasAttr(MPCDialect::kSchemeAttrName)) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

FailureOr<Value> lowerBuiltinOp(Operation* op, Scheme scheme,
                                ValueRange operands, OpBuilder& b) {
  Location loc = op->getLoc();
  return llvm::TypeSwitch<Operation*, FailureOr<Value>>(op)
      .Case<arith::AddIOp, secret_sharing::AddOp, garbled_circuit::AddOp>(
          [&](auto) -> Value {
            if (scheme == Scheme::kSecretSharing) {
              return secret_sharing::AddOp::create(b, loc, operands[0],
                                                   operands[1])
                  .getOutput();
            }
            return garbled_circuit::AddOp::create(b, loc, operands[0],
                                                  operands[1])
                .getOutput();
          })
      .Case<arith::SubIOp, secret_sharing::SubOp, garbled_circuit::SubOp>(
          [&](auto) -> Value {
            if (scheme == Scheme::kSecretSharing) {
              return secret_sharing::SubOp::create(b, loc, operands[0],
                                                   operands[1])
                  .getOutput();
            }
            return garbled_circuit::SubOp::create(b, loc, operands[0],
                                                  operands[1])
                .getOutput();
          })
      .Case<arith::MulIOp, secret_sharing::MulOp, garbled_circuit::MulOp>(
          [&](auto) -> Value {
            if (scheme == Scheme::kSecretSharing) {
              return secret_sharing::MulOp::create(b, loc, operands[0],
                                                   operands[1])
                  .getOutput();
            }
            return garbled_circuit::MulOp::create(b, loc, operands[0],
                                                  operands[1])
                .getOutput();
          })
      .Case<arith::CmpIOp, garbled_circuit::CmpOp>(
          [&](auto cmpOp) -> FailureOr<Value> {
            if (scheme != Scheme::kGarbledCircuit) {
              return op->emitOpError()
                     << "cannot be implemented in built-in scheme '"
                     << schemeName(scheme)
                     << "' (use 'garbled_circuit' or provide an mpc.kernel)";
            }
            Type bitType =
                garbled_circuit::getGarbledBitType(operands[0].getType());
            return garbled_circuit::CmpOp::create(b, loc, bitType,
                                                  cmpOp.getPredicate(),
                                                  operands[0], operands[1])
                .getOutput();
          })
      .Case<arith::SelectOp, garbled_circuit::SelectOp>(
          [&](auto) -> FailureOr<Value> {
            if (scheme != Scheme::kGarbledCircuit) {
              return op->emitOpError()
                     << "cannot be implemented in built-in scheme '"
                     << schemeName(scheme)
                     << "' (use 'garbled_circuit' or provide an mpc.kernel)";
            }
            return garbled_circuit::SelectOp::create(
                       b, loc, operands[1].getType(), operands[0], operands[1],
                       operands[2])
                .getOutput();
          })
      .Default([&](Operation* unsupported) -> FailureOr<Value> {
        return unsupported->emitOpError()
               << "cannot be implemented in built-in scheme '"
               << schemeName(scheme) << "' (provide an mpc.kernel instead)";
      });
}

LogicalResult lowerFunction(func::FuncOp funcOp,
                            SymbolTableCollection& symbolTable) {
  if (funcOp.isDeclaration() || !functionNeedsLowering(funcOp)) {
    return success();
  }
  if (!funcOp.getBody().hasOneBlock()) {
    return funcOp.emitOpError(
        "mpc-implement-kernels currently supports only single-block functions");
  }

  DenseMap<Value, Value> valueMap;
  SmallVector<Operation*> opsToErase;
  OpBuilder b(funcOp.getContext());

  auto resolveValue = [&](Value v) -> Value {
    auto it = valueMap.find(v);
    return it != valueMap.end() ? it->second : v;
  };

  // 1. Lower annotated / secret function arguments to concrete MPC types.
  SmallVector<Type> newInputTypes = llvm::to_vector(funcOp.getArgumentTypes());
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    auto schemeAttr =
        funcOp.getArgAttrOfType<SchemeAttr>(idx, MPCDialect::kSchemeAttrName);
    bool isSecretArg =
        funcOp.getArgAttr(idx, secret::SecretDialect::kArgSecretAttrName) !=
            nullptr ||
        isa<secret::SecretType>(arg.getType());

    if (std::optional<Scheme> existingScheme =
            getSchemeForType(arg.getType())) {
      if (schemeAttr) {
        std::optional<Scheme> attrScheme = parseSchemeAttr(schemeAttr);
        if (!attrScheme) {
          return funcOp.emitOpError()
                 << "argument #" << idx << " has unknown mpc.scheme '"
                 << schemeAttr.getScheme() << "'";
        }
        if (*attrScheme != *existingScheme) {
          return funcOp.emitOpError()
                 << "argument #" << idx << " has type " << arg.getType()
                 << " (scheme '" << schemeName(*existingScheme)
                 << "'), which conflicts with mpc.scheme '"
                 << schemeAttr.getScheme() << "'";
        }
        funcOp.removeArgAttr(idx, MPCDialect::kSchemeAttrName);
      }
      funcOp.removeArgAttr(idx, secret::SecretDialect::kArgSecretAttrName);
      valueMap[arg] = arg;
    } else if (schemeAttr) {
      std::optional<Scheme> scheme = parseSchemeAttr(schemeAttr);
      if (!scheme) {
        return funcOp.emitOpError()
               << "argument #" << idx << " has unknown mpc.scheme '"
               << schemeAttr.getScheme() << "'";
      }
      Type cleartextTy = unwrapCleartextType(arg.getType());
      if (!isSignlessScalarInteger(cleartextTy)) {
        return funcOp.emitOpError()
               << "argument #" << idx << " has cleartext type " << cleartextTy
               << ", which is not supported by scheme '" << schemeName(*scheme)
               << "'";
      }
      Type newArgTy = getTypeForScheme(cleartextTy, *scheme);
      newInputTypes[idx] = newArgTy;
      arg.setType(newArgTy);
      funcOp.removeArgAttr(idx, MPCDialect::kSchemeAttrName);
      funcOp.removeArgAttr(idx, secret::SecretDialect::kArgSecretAttrName);
      valueMap[arg] = arg;
    } else if (isSecretArg) {
      return funcOp.emitOpError()
             << "secret argument #" << idx
             << " has no 'mpc.scheme' annotation (run '--mpc-partition' first)";
    }
  }

  SmallVector<Operation*> topLevelOps;
  for (Operation& op : funcOp.front()) {
    topLevelOps.push_back(&op);
  }

  // 2. Recursively lower operations, unwrapping secret.generic and updating
  // RegionBranchOpInterface types from their incoming forwarding operands.
  std::function<LogicalResult(ArrayRef<Operation*>, Operation*)> lowerOps =
      [&](ArrayRef<Operation*> ops, Operation* unwrapTarget) -> LogicalResult {
    for (Operation* op : ops) {
      if (isa<secret::YieldOp>(op) || isRegionBranchTerminatorOfParent(op)) {
        continue;
      }

      if (auto genericOp = dyn_cast<secret::GenericOp>(op)) {
        if (!genericOp.getRegion().hasOneBlock()) {
          return genericOp.emitOpError(
              "multi-block secret.generic is not supported in "
              "mpc-implement-kernels");
        }
        Block* genericBody = genericOp.getBody();
        for (auto [argIdx, bodyArg] :
             llvm::enumerate(genericBody->getArguments())) {
          Value outer = resolveValue(genericOp.getOperand(argIdx));
          valueMap[bodyArg] = outer;
          if (!isa<MPCTypeInterface>(outer.getType())) {
            bodyArg.replaceAllUsesWith(outer);
          }
        }

        SmallVector<Operation*> innerOps;
        for (Operation& innerOp : genericBody->without_terminator()) {
          innerOps.push_back(&innerOp);
        }
        if (failed(lowerOps(innerOps, /*unwrapTarget=*/genericOp))) {
          return failure();
        }

        auto yieldOp = cast<secret::YieldOp>(genericBody->getTerminator());
        for (auto [resIdx, yieldVal] : llvm::enumerate(yieldOp.getOperands())) {
          Value loweredYield = resolveValue(yieldVal);
          valueMap[genericOp.getResult(resIdx)] = loweredYield;
          if (!isa<MPCTypeInterface>(loweredYield.getType())) {
            genericOp.getResult(resIdx).replaceAllUsesWith(loweredYield);
          }
        }
        opsToErase.push_back(genericOp);
        continue;
      }

      if (auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op)) {
        for (Region& region : op->getRegions()) {
          if (!region.empty() && !region.hasOneBlock()) {
            return op->emitOpError(
                "multi-block regions inside RegionBranchOpInterface are not "
                "supported in mpc-implement-kernels");
          }
        }
        if (unwrapTarget) {
          op->moveBefore(unwrapTarget);
        }

        RegionBranchSuccessorMapping operandToInputs;
        regionBranchOp.getSuccessorOperandInputMapping(operandToInputs);

        DenseSet<OpOperand*> forwardedOperands;
        DenseSet<Value> allTargetSet;
        llvm::EquivalenceClasses<Value> eqClasses;
        SmallVector<OpOperand*> orderedForwardingOperands;
        auto recordForwardingOperand = [&](OpOperand& opd) {
          auto it = operandToInputs.find(&opd);
          if (it == operandToInputs.end()) return;
          forwardedOperands.insert(&opd);
          orderedForwardingOperands.push_back(&opd);
          for (Value target : it->second) {
            allTargetSet.insert(target);
            eqClasses.unionSets(it->second.front(), target);
          }
        };
        for (OpOperand& opd : op->getOpOperands()) {
          recordForwardingOperand(opd);
        }
        for (Region& region : op->getRegions()) {
          if (region.empty()) continue;
          Operation* terminator = region.front().getTerminator();
          if (!isa<RegionBranchTerminatorOpInterface>(terminator)) continue;
          for (OpOperand& opd : terminator->getOpOperands()) {
            recordForwardingOperand(opd);
          }
        }

        // Verify non-forwarding control-flow operands (e.g. scf.if condition,
        // scf.for bounds) are public.
        for (OpOperand& opd : op->getOpOperands()) {
          if (forwardedOperands.contains(&opd)) continue;
          Value resolved = resolveValue(opd.get());
          if (isa<MPCTypeInterface, secret::SecretType>(resolved.getType())) {
            return op->emitOpError()
                   << "secret control-flow operand #" << opd.getOperandNumber()
                   << " is not supported in mpc-implement-kernels";
          }
          if (resolved != opd.get()) {
            opd.set(resolved);
          }
        }

        // Snapshot each region's original ops before lowering.
        SmallVector<SmallVector<Operation*>> regionOrigOps;
        regionOrigOps.reserve(op->getNumRegions());
        for (Region& region : op->getRegions()) {
          SmallVector<Operation*> rOps;
          if (!region.empty()) {
            for (Operation& innerOp : region.front()) {
              rOps.push_back(&innerOp);
            }
          }
          regionOrigOps.push_back(std::move(rOps));
        }

        // Infers the lowered type for an equivalence class from all forwarding
        // operands belonging to `op` or to regions strictly before
        // `beforeRegionIdx` (pass `op->getNumRegions()` after all regions are
        // lowered).
        auto inferClassType =
            [&](Value member,
                unsigned beforeRegionIdx) -> FailureOr<std::optional<Type>> {
          Value leader = eqClasses.getLeaderValue(member);
          std::optional<Type> inferred;
          for (OpOperand* operand : orderedForwardingOperands) {
            const SmallVector<Value>& inputs = operandToInputs[operand];
            if (inputs.empty()) continue;
            if (eqClasses.getLeaderValue(inputs.front()) != leader) continue;
            Operation* owner = operand->getOwner();
            if (owner != op) {
              Region* ownerRegion = owner->getParentRegion();
              if (!ownerRegion || ownerRegion->getParentOp() != op ||
                  ownerRegion->getRegionNumber() >= beforeRegionIdx) {
                continue;
              }
            }
            Type srcTy = resolveValue(operand->get()).getType();
            if (!inferred.has_value()) {
              inferred = srcTy;
            } else if (*inferred != srcTy) {
              return owner->emitOpError()
                     << "forwarding operand #" << operand->getOperandNumber()
                     << " has type " << srcTy
                     << ", which disagrees with incoming type " << *inferred
                     << " for the same control-flow value (insert "
                        "'mpc.convert_scheme' or run '--mpc-partition')";
            }
          }
          return inferred;
        };

        // Lower regions in index order, updating each region's block argument
        // types from already-lowered entry/predecessor forwarding operands.
        for (unsigned r = 0; r < op->getNumRegions(); ++r) {
          Region& region = op->getRegion(r);
          if (region.empty()) continue;
          for (BlockArgument arg : region.front().getArguments()) {
            if (!allTargetSet.contains(arg)) continue;
            FailureOr<std::optional<Type>> inferred = inferClassType(arg, r);
            if (failed(inferred)) return failure();
            if (inferred->has_value() && isa<MPCTypeInterface>(**inferred)) {
              if (isa<MPCTypeInterface>(arg.getType()) &&
                  arg.getType() != **inferred) {
                return op->emitOpError()
                       << "region #" << r << " block argument #"
                       << arg.getArgNumber() << " has type " << arg.getType()
                       << ", which disagrees with incoming type " << **inferred;
              }
              arg.setType(**inferred);
              valueMap[arg] = arg;
            } else if (isa<MPCTypeInterface>(arg.getType())) {
              valueMap[arg] = arg;
            } else if (isa<secret::SecretType>(arg.getType())) {
              return op->emitOpError()
                     << "secret region #" << r << " block argument #"
                     << arg.getArgNumber()
                     << " has no incoming MPC scheme (run '--mpc-partition' "
                        "first)";
            }
          }
          if (failed(lowerOps(regionOrigOps[r], /*unwrapTarget=*/nullptr))) {
            return failure();
          }
        }

        // Update op result types from all lowered forwarding operands.
        for (OpResult res : op->getResults()) {
          if (!allTargetSet.contains(res)) continue;
          FailureOr<std::optional<Type>> inferred =
              inferClassType(res, op->getNumRegions());
          if (failed(inferred)) return failure();
          if (inferred->has_value() && isa<MPCTypeInterface>(**inferred)) {
            if (isa<MPCTypeInterface>(res.getType()) &&
                res.getType() != **inferred) {
              return op->emitOpError()
                     << "result #" << res.getResultNumber() << " has type "
                     << res.getType() << ", which disagrees with incoming type "
                     << **inferred;
            }
            res.setType(**inferred);
            valueMap[res] = res;
          } else if (isa<MPCTypeInterface>(res.getType())) {
            valueMap[res] = res;
          } else if (isa<secret::SecretType>(res.getType())) {
            return op->emitOpError()
                   << "secret result #" << res.getResultNumber()
                   << " has no incoming MPC scheme (run '--mpc-partition' "
                      "first)";
          }
        }

        // Rewrite and verify every forwarding operand (entry operands and
        // terminator operands, including loop backedges and if/else yields) as
        // well as non-forwarding terminator operands (e.g. scf.condition).
        for (OpOperand* operand : orderedForwardingOperands) {
          const SmallVector<Value>& inputs = operandToInputs[operand];
          if (inputs.empty()) continue;
          Value loweredSrc = resolveValue(operand->get());
          Type expectedTy = inputs.front().getType();
          if (loweredSrc.getType() != expectedTy) {
            return operand->getOwner()->emitOpError()
                   << "forwarding operand #" << operand->getOperandNumber()
                   << " has type " << loweredSrc.getType() << ", expected "
                   << expectedTy
                   << " (insert 'mpc.convert_scheme' or run '--mpc-partition')";
          }
          if (loweredSrc != operand->get()) {
            operand->set(loweredSrc);
          }
        }
        for (Region& region : op->getRegions()) {
          if (region.empty()) continue;
          Operation* terminator = region.front().getTerminator();
          if (!isa<RegionBranchTerminatorOpInterface>(terminator)) continue;
          for (OpOperand& opd : terminator->getOpOperands()) {
            if (forwardedOperands.contains(&opd)) continue;
            Value resolved = resolveValue(opd.get());
            if (isa<MPCTypeInterface, secret::SecretType>(resolved.getType())) {
              return terminator->emitOpError()
                     << "secret control-flow operand #"
                     << opd.getOperandNumber()
                     << " is not supported in mpc-implement-kernels";
            }
            if (resolved != opd.get()) {
              opd.set(resolved);
            }
          }
        }
        continue;
      }

      if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
        SmallVector<Type> newResultTypes;
        newResultTypes.reserve(returnOp.getNumOperands());
        for (auto [resIdx, retVal] : llvm::enumerate(returnOp.getOperands())) {
          Value loweredRet = resolveValue(retVal);
          auto schemeAttr = funcOp.getResultAttrOfType<SchemeAttr>(
              resIdx, MPCDialect::kSchemeAttrName);
          if (schemeAttr) {
            std::optional<Scheme> expected = parseSchemeAttr(schemeAttr);
            if (!expected) {
              return funcOp.emitOpError()
                     << "result #" << resIdx << " has unknown mpc.scheme '"
                     << schemeAttr.getScheme() << "'";
            }
            std::optional<Scheme> actual =
                getSchemeForType(loweredRet.getType());
            if (!actual || *actual != *expected) {
              return returnOp.emitOpError()
                     << "return value #" << resIdx << " has type "
                     << loweredRet.getType() << ", but function result #"
                     << resIdx << " requires scheme '" << schemeName(*expected)
                     << "' (insert 'mpc.convert_scheme' or run "
                        "'--mpc-partition')";
            }
            funcOp.removeResultAttr(resIdx, MPCDialect::kSchemeAttrName);
          } else if (auto existingResScheme =
                         getSchemeForType(funcOp.getResultTypes()[resIdx])) {
            if (loweredRet.getType() != funcOp.getResultTypes()[resIdx]) {
              return returnOp.emitOpError()
                     << "return value #" << resIdx << " has type "
                     << loweredRet.getType() << ", but function signature "
                     << "expects " << funcOp.getResultTypes()[resIdx];
            }
          } else if (isa<secret::SecretType>(loweredRet.getType())) {
            return returnOp.emitOpError()
                   << "return value #" << resIdx
                   << " was not lowered from secret type (run "
                      "'--mpc-partition' first)";
          }
          funcOp.removeResultAttr(resIdx,
                                  secret::SecretDialect::kArgSecretAttrName);
          returnOp.setOperand(resIdx, loweredRet);
          newResultTypes.push_back(loweredRet.getType());
        }
        funcOp.setFunctionType(FunctionType::get(
            funcOp.getContext(), newInputTypes, newResultTypes));
        continue;
      }

      if (auto convSchemeOp = dyn_cast<ConvertSchemeOp>(op)) {
        std::optional<Scheme> from = parseSchemeAttr(convSchemeOp.getFrom());
        std::optional<Scheme> to = parseSchemeAttr(convSchemeOp.getTo());
        if (!from) {
          return convSchemeOp.emitOpError()
                 << "unknown source mpc.scheme '"
                 << convSchemeOp.getFrom().getScheme() << "'";
        }
        if (!to) {
          return convSchemeOp.emitOpError()
                 << "unknown destination mpc.scheme '"
                 << convSchemeOp.getTo().getScheme() << "'";
        }
        Value loweredIn = resolveValue(convSchemeOp.getInput());
        std::optional<Scheme> actualFrom =
            getSchemeForType(loweredIn.getType());
        if (!actualFrom || *actualFrom != *from) {
          return convSchemeOp.emitOpError()
                 << "operand has type " << loweredIn.getType()
                 << ", which does not match source scheme '"
                 << schemeName(*from) << "'";
        }
        b.setInsertionPoint(unwrapTarget ? unwrapTarget : op);
        Value loweredOut = loweredIn;
        if (*from != *to) {
          Type cleartextTy = unwrapCleartextType(loweredIn.getType());
          if (!isSignlessScalarInteger(cleartextTy)) {
            return convSchemeOp.emitOpError()
                   << "unsupported cleartext type " << cleartextTy;
          }
          Type dstType = getTypeForScheme(cleartextTy, *to);
          loweredOut = ConvertOp::create(b, op->getLoc(), dstType, loweredIn)
                           .getOutput();
        }
        valueMap[convSchemeOp.getOutput()] = loweredOut;
        if (!unwrapTarget) {
          opsToErase.push_back(op);
        }
        continue;
      }

      if (op->hasAttr(MPCDialect::kKernelCandidatesAttrName)) {
        return op->emitOpError(
            "has unresolved 'mpc.kernel_candidates' (run '--mpc-partition' "
            "first)");
      }

      if (auto kernelAttr =
              op->getAttrOfType<KernelAttr>(MPCDialect::kKernelAttrName)) {
        KernelOp kernel = symbolTable.lookupNearestSymbolFrom<KernelOp>(
            op, kernelAttr.getKernel());
        if (!kernel) {
          return op->emitOpError()
                 << "kernel '@" << kernelAttr.getKernel().getValue()
                 << "' not found";
        }
        FunctionType kernelTy = kernel.getFunctionType();
        SmallVector<Value> loweredOperands;
        loweredOperands.reserve(op->getNumOperands());
        for (auto [m, operand] : llvm::enumerate(op->getOperands())) {
          Value lowered = resolveValue(operand);
          if (lowered.getType() != kernelTy.getInput(m)) {
            return op->emitOpError()
                   << "operand #" << m << " has type " << lowered.getType()
                   << ", but kernel '@" << kernel.getSymName() << "' expects "
                   << kernelTy.getInput(m)
                   << " (insert 'mpc.convert_scheme' or run '--mpc-partition')";
          }
          loweredOperands.push_back(lowered);
        }

        b.setInsertionPoint(unwrapTarget ? unwrapTarget : op);
        IRMapping mapping;
        Block& kernelBody = kernel.getBody().front();
        for (auto [arg, val] :
             llvm::zip(kernelBody.getArguments(), loweredOperands)) {
          mapping.map(arg, val);
        }
        for (Operation& bodyOp : kernelBody.without_terminator()) {
          b.clone(bodyOp, mapping);
        }
        auto yieldOp = cast<YieldOp>(kernelBody.getTerminator());
        for (auto [r, origRes, yieldVal] :
             llvm::enumerate(op->getResults(), yieldOp.getValues())) {
          Value newRes = mapping.lookupOrDefault(yieldVal);
          valueMap[origRes] = newRes;
          if (!isa<MPCTypeInterface>(newRes.getType())) {
            origRes.replaceAllUsesWith(newRes);
          }
        }
        if (!unwrapTarget) {
          opsToErase.push_back(op);
        }
        continue;
      }

      if (auto schemeAttr =
              op->getAttrOfType<SchemeAttr>(MPCDialect::kSchemeAttrName)) {
        std::optional<Scheme> scheme = parseSchemeAttr(schemeAttr);
        if (!scheme) {
          return op->emitOpError()
                 << "unknown mpc.scheme '" << schemeAttr.getScheme() << "'";
        }
        SmallVector<Value> loweredOperands;
        loweredOperands.reserve(op->getNumOperands());
        for (auto [m, operand] : llvm::enumerate(op->getOperands())) {
          Value lowered = resolveValue(operand);
          std::optional<Scheme> opdScheme = getSchemeForType(lowered.getType());
          if (!opdScheme || *opdScheme != *scheme) {
            return op->emitOpError()
                   << "operand #" << m << " has type " << lowered.getType()
                   << ", but op requires scheme '" << schemeName(*scheme)
                   << "' (insert 'mpc.convert_scheme' or run "
                      "'--mpc-partition')";
          }
          loweredOperands.push_back(lowered);
        }
        b.setInsertionPoint(unwrapTarget ? unwrapTarget : op);
        FailureOr<Value> lowered =
            lowerBuiltinOp(op, *scheme, loweredOperands, b);
        if (failed(lowered)) return failure();
        valueMap[op->getResult(0)] = *lowered;
        if (!unwrapTarget) {
          opsToErase.push_back(op);
        }
        continue;
      }

      // Already-lowered concrete MPC operations are preserved (updating any
      // remapped operands).
      if (auto convOp = dyn_cast<ConvertOp>(op)) {
        Value loweredIn = resolveValue(convOp.getInput());
        if (loweredIn.getType() != convOp.getInput().getType()) {
          return convOp.emitOpError()
                 << "operand has type " << loweredIn.getType() << ", expected "
                 << convOp.getInput().getType();
        }
        if (loweredIn != convOp.getInput()) {
          convOp.getInputMutable().set(loweredIn);
        }
        if (unwrapTarget) {
          op->moveBefore(unwrapTarget);
        }
        valueMap[convOp.getOutput()] = convOp.getOutput();
        continue;
      }

      if (isa<secret_sharing::AddOp, secret_sharing::SubOp,
              secret_sharing::MulOp, garbled_circuit::AddOp,
              garbled_circuit::SubOp, garbled_circuit::MulOp,
              garbled_circuit::CmpOp, garbled_circuit::SelectOp>(op)) {
        for (OpOperand& opd : op->getOpOperands()) {
          Value lowered = resolveValue(opd.get());
          if (lowered.getType() != opd.get().getType()) {
            return op->emitOpError()
                   << "operand #" << opd.getOperandNumber() << " has type "
                   << lowered.getType() << ", expected " << opd.get().getType();
          }
          if (lowered != opd.get()) {
            opd.set(lowered);
          }
        }
        if (unwrapTarget) {
          op->moveBefore(unwrapTarget);
        }
        for (OpResult res : op->getResults()) {
          valueMap[res] = res;
        }
        continue;
      }

      // Check that unannotated ops do not touch secret/MPC values.
      for (OpOperand& opd : op->getOpOperands()) {
        Value resolved = resolveValue(opd.get());
        if (isa<MPCTypeInterface, secret::SecretType>(resolved.getType())) {
          return op->emitOpError(
              "secret operation has neither 'mpc.scheme' nor 'mpc.kernel' "
              "(run '--mpc-partition' first)");
        }
        if (resolved != opd.get()) {
          opd.set(resolved);
        }
      }
      for (OpResult res : op->getResults()) {
        if (isa<MPCTypeInterface, secret::SecretType>(res.getType())) {
          return op->emitOpError(
              "secret operation has neither 'mpc.scheme' nor 'mpc.kernel' "
              "(run '--mpc-partition' first)");
        }
      }
      if (unwrapTarget) {
        op->moveBefore(unwrapTarget);
      }
    }
    return success();
  };

  if (failed(lowerOps(topLevelOps, /*unwrapTarget=*/nullptr))) {
    return failure();
  }

  // 3. Erase replaced operations in reverse order so consumers are removed
  // before producers.
  for (Operation* op : llvm::reverse(opsToErase)) {
    op->erase();
  }

  return success();
}

}  // namespace

struct MPCImplementKernels
    : impl::MPCImplementKernelsBase<MPCImplementKernels> {
  using MPCImplementKernelsBase::MPCImplementKernelsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTableCollection symbolTable;

    SmallVector<func::FuncOp> funcs;
    module.walk([&](func::FuncOp funcOp) { funcs.push_back(funcOp); });
    for (func::FuncOp funcOp : funcs) {
      if (failed(lowerFunction(funcOp, symbolTable))) {
        signalPassFailure();
        return;
      }
    }
  }
};

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
