#include "lib/Dialect/MPC/Transforms/Partition.h"

#include <functional>
#include <utility>

#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionAnalysis.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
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
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"           // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"          // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"          // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"                // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"            // from @llvm-project
#include "mlir/include/mlir/Interfaces/ControlFlowInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

#define DEBUG_TYPE "mpc-partition"

namespace mlir {
namespace heir {
namespace mpc {

#define GEN_PASS_DEF_MPCPARTITION
#include "lib/Dialect/MPC/Transforms/Passes.h.inc"

namespace {

Type unwrapCleartextType(Type type) {
  if (auto secretTy = dyn_cast<secret::SecretType>(type)) {
    return secretTy.getValueType();
  }
  if (auto mpcTy = dyn_cast<MPCTypeInterface>(type)) {
    return mpcTy.getCleartextType();
  }
  return type;
}

bool isRegionBranchTerminatorOfParent(Operation* op) {
  Operation* parent = op->getParentOp();
  return isa<RegionBranchTerminatorOpInterface>(op) && parent &&
         isa<RegionBranchOpInterface>(parent);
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
      .Case<arith::CmpIOp, garbled_circuit::CmpOp>([&](auto cmpOp) -> Value {
        Type bitType =
            garbled_circuit::getGarbledBitType(operands[0].getType());
        return garbled_circuit::CmpOp::create(b, loc, bitType,
                                              cmpOp.getPredicate(), operands[0],
                                              operands[1])
            .getOutput();
      })
      .Case<arith::SelectOp, garbled_circuit::SelectOp>([&](auto) -> Value {
        return garbled_circuit::SelectOp::create(b, loc, operands[1].getType(),
                                                 operands[0], operands[1],
                                                 operands[2])
            .getOutput();
      })
      .Case<ConvertOp>([&](ConvertOp convOp) -> Value {
        Type dstType = convOp.getOutput().getType();
        if (operands[0].getType() == dstType) return operands[0];
        return ConvertOp::create(b, loc, dstType, operands[0]).getOutput();
      })
      .Default([&](Operation* unsupported) -> FailureOr<Value> {
        return unsupported->emitOpError(
            "cannot lower unpinned operation in mpc-partition");
      });
}

LogicalResult rewriteFunction(func::FuncOp funcOp,
                              const FunctionPartition& partition) {
  // Snapshot top-level ops before mutating the block so we do not revisit
  // newly inserted ops.
  SmallVector<Operation*> topLevelOps;
  for (Operation& op : funcOp.front()) {
    topLevelOps.push_back(&op);
  }

  // Maps (canonical original Value, scheme) -> lowered Value in that scheme.
  DenseMap<std::pair<Value, int>, Value> valueMap;
  SmallVector<Operation*> opsToErase;
  OpBuilder b(funcOp.getContext());

  auto registerValueAndConversions = [&](Value origCanonicalVal,
                                         Value nativeVal, Scheme nativeScheme,
                                         Location loc) {
    valueMap[{origCanonicalVal, static_cast<int>(nativeScheme)}] = nativeVal;
    auto convIt = partition.valueConversions.find(origCanonicalVal);
    if (convIt == partition.valueConversions.end()) return;
    Type cleartextTy = unwrapCleartextType(nativeVal.getType());
    for (Scheme dstScheme : convIt->second) {
      if (dstScheme == nativeScheme) continue;
      Type dstType = getTypeForScheme(cleartextTy, dstScheme);
      Value converted =
          ConvertOp::create(b, loc, dstType, nativeVal).getOutput();
      valueMap[{origCanonicalVal, static_cast<int>(dstScheme)}] = converted;
    }
  };

  auto lowerTrackedOp = [&](Operation* op, const OpAssignment& assign,
                            bool recordForErase) -> LogicalResult {
    SmallVector<Value> loweredOperands;
    loweredOperands.reserve(op->getNumOperands());
    for (auto [m, operand] : llvm::enumerate(op->getOperands())) {
      if (assign.operandSchemes[m].has_value()) {
        Value canon = partition.getCanonicalValue(operand);
        Value mapped = valueMap.lookup(
            {canon, static_cast<int>(*assign.operandSchemes[m])});
        if (!mapped) {
          return op->emitOpError()
                 << "internal error: missing lowered operand #" << m;
        }
        loweredOperands.push_back(mapped);
      } else {
        loweredOperands.push_back(operand);
      }
    }

    SmallVector<Value> loweredResults;
    if (assign.pinnedKernel) {
      IRMapping mapping;
      KernelOp kernel = assign.pinnedKernel;
      Block& kernelBody = kernel.getBody().front();
      for (auto [arg, val] :
           llvm::zip(kernelBody.getArguments(), loweredOperands)) {
        mapping.map(arg, val);
      }
      for (Operation& bodyOp : kernelBody.without_terminator()) {
        b.clone(bodyOp, mapping);
      }
      auto yieldOp = cast<YieldOp>(kernelBody.getTerminator());
      for (Value yieldVal : yieldOp.getValues()) {
        loweredResults.push_back(mapping.lookupOrDefault(yieldVal));
      }
    } else {
      if (!assign.scheme.has_value()) {
        return op->emitOpError("internal error: missing selected scheme");
      }
      FailureOr<Value> lowered =
          lowerBuiltinOp(op, *assign.scheme, loweredOperands, b);
      if (failed(lowered)) return failure();
      loweredResults.push_back(*lowered);
    }

    for (auto [r, origRes] : llvm::enumerate(op->getResults())) {
      Value newRes = loweredResults[r];
      if (assign.resultSchemes[r].has_value()) {
        registerValueAndConversions(origRes, newRes, *assign.resultSchemes[r],
                                    op->getLoc());
      } else {
        origRes.replaceAllUsesWith(newRes);
      }
    }

    if (recordForErase) {
      opsToErase.push_back(op);
    }
    return success();
  };

  // 1. Update function arguments and insert any input conversions at the start
  // of the entry block.
  SmallVector<Type> newInputTypes = llvm::to_vector(funcOp.getArgumentTypes());
  b.setInsertionPointToStart(&funcOp.front());
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    auto schemeIt = partition.valueNativeScheme.find(arg);
    if (schemeIt == partition.valueNativeScheme.end()) continue;

    Scheme nativeScheme = schemeIt->second;
    Type cleartextTy = unwrapCleartextType(arg.getType());
    Type newArgTy = getTypeForScheme(cleartextTy, nativeScheme);
    newInputTypes[idx] = newArgTy;
    arg.setType(newArgTy);
    funcOp.removeArgAttr(idx, secret::SecretDialect::kArgSecretAttrName);
    registerValueAndConversions(arg, arg, nativeScheme, funcOp.getLoc());
  }

  // 2. Recursively rewrite operations across top-level blocks, unwrapped
  // secret.generic bodies, and RegionBranchOpInterface regions.
  std::function<LogicalResult(ArrayRef<Operation*>, Operation*)> rewriteOps =
      [&](ArrayRef<Operation*> ops, Operation* unwrapTarget) -> LogicalResult {
    for (Operation* op : ops) {
      if (isa<secret::YieldOp>(op) || isRegionBranchTerminatorOfParent(op)) {
        continue;
      }

      if (auto genericOp = dyn_cast<secret::GenericOp>(op)) {
        Block* genericBody = genericOp.getBody();
        // Point uses of non-secret block args at the outer operand before
        // moving public ops or RegionBranchOps out of the generic body.
        for (auto [argIdx, bodyArg] :
             llvm::enumerate(genericBody->getArguments())) {
          Value outer = genericOp.getOperand(argIdx);
          if (!partition.valueNativeScheme.contains(
                  partition.getCanonicalValue(outer))) {
            bodyArg.replaceAllUsesWith(outer);
          }
        }

        SmallVector<Operation*> innerOps;
        for (Operation& innerOp : genericBody->without_terminator()) {
          innerOps.push_back(&innerOp);
        }
        if (failed(rewriteOps(innerOps, /*unwrapTarget=*/genericOp))) {
          return failure();
        }

        auto yieldOp = cast<secret::YieldOp>(genericBody->getTerminator());
        for (auto [resIdx, yieldVal] : llvm::enumerate(yieldOp.getOperands())) {
          if (!partition.valueNativeScheme.contains(
                  partition.getCanonicalValue(yieldVal))) {
            genericOp.getResult(resIdx).replaceAllUsesWith(yieldVal);
          }
        }
        opsToErase.push_back(genericOp);
        continue;
      }

      if (auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op)) {
        if (unwrapTarget) {
          op->moveBefore(unwrapTarget);
        }

        // Snapshot each region's original ops before inserting block-arg
        // conversions at block entry.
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

        // Materialize secret region block arguments and any in-region
        // conversions on them.
        for (Region& region : op->getRegions()) {
          if (region.empty()) continue;
          b.setInsertionPointToStart(&region.front());
          for (BlockArgument arg : region.front().getArguments()) {
            auto schemeIt = partition.valueNativeScheme.find(arg);
            if (schemeIt == partition.valueNativeScheme.end()) continue;
            Scheme nativeScheme = schemeIt->second;
            Type newArgTy = getTypeForScheme(unwrapCleartextType(arg.getType()),
                                             nativeScheme);
            arg.setType(newArgTy);
            registerValueAndConversions(arg, arg, nativeScheme, op->getLoc());
          }
        }

        // Recursively rewrite each region's body in place.
        for (size_t r = 0; r < op->getNumRegions(); ++r) {
          if (failed(rewriteOps(regionOrigOps[r], /*unwrapTarget=*/nullptr))) {
            return failure();
          }
        }

        // Materialize secret op results and any post-op conversions on them.
        b.setInsertionPointAfter(op);
        for (OpResult res : op->getResults()) {
          auto schemeIt = partition.valueNativeScheme.find(res);
          if (schemeIt == partition.valueNativeScheme.end()) continue;
          Scheme nativeScheme = schemeIt->second;
          Type newResTy = getTypeForScheme(unwrapCleartextType(res.getType()),
                                           nativeScheme);
          res.setType(newResTy);
          registerValueAndConversions(res, res, nativeScheme, op->getLoc());
        }

        // Rewrite all secret forwarding operands (both entry operands on the
        // RegionBranchOp and terminator operands inside its regions).
        RegionBranchSuccessorMapping operandToInputs;
        regionBranchOp.getSuccessorOperandInputMapping(operandToInputs);
        for (auto& [operand, inputs] : operandToInputs) {
          if (inputs.empty()) continue;
          auto targetIt = partition.valueNativeScheme.find(inputs.front());
          if (targetIt == partition.valueNativeScheme.end()) continue;
          Scheme targetScheme = targetIt->second;
          Value canonSrc = partition.getCanonicalValue(operand->get());
          Value loweredSrc =
              valueMap.lookup({canonSrc, static_cast<int>(targetScheme)});
          if (!loweredSrc) {
            return operand->getOwner()->emitOpError()
                   << "internal error: missing lowered forwarding operand #"
                   << operand->getOperandNumber();
          }
          operand->set(loweredSrc);
        }
        continue;
      }

      if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
        SmallVector<Type> newResultTypes;
        newResultTypes.reserve(returnOp.getNumOperands());
        for (auto [resIdx, retVal] : llvm::enumerate(returnOp.getOperands())) {
          Value canon = partition.getCanonicalValue(retVal);
          auto schemeIt = partition.valueNativeScheme.find(canon);
          if (schemeIt != partition.valueNativeScheme.end()) {
            Scheme targetScheme =
                getSchemeForType(funcOp.getResultTypes()[resIdx])
                    .value_or(schemeIt->second);
            Value loweredRet =
                valueMap.lookup({canon, static_cast<int>(targetScheme)});
            if (!loweredRet) {
              return returnOp.emitOpError()
                     << "internal error: missing lowered return value #"
                     << resIdx;
            }
            returnOp.setOperand(resIdx, loweredRet);
            newResultTypes.push_back(loweredRet.getType());
            funcOp.removeResultAttr(resIdx,
                                    secret::SecretDialect::kArgSecretAttrName);
          } else {
            newResultTypes.push_back(retVal.getType());
          }
        }
        funcOp.setFunctionType(FunctionType::get(
            funcOp.getContext(), newInputTypes, newResultTypes));
        continue;
      }

      auto assignIt = partition.opAssignments.find(op);
      if (assignIt != partition.opAssignments.end()) {
        b.setInsertionPoint(unwrapTarget ? unwrapTarget : op);
        // Ops directly inside an unwrapped secret.generic are destroyed with
        // the generic; all other replaced ops must be erased explicitly.
        bool recordForErase = (unwrapTarget == nullptr);
        if (failed(lowerTrackedOp(op, assignIt->second, recordForErase))) {
          return failure();
        }
      } else if (unwrapTarget) {
        op->moveBefore(unwrapTarget);
      }
    }
    return success();
  };

  if (failed(rewriteOps(topLevelOps, /*unwrapTarget=*/nullptr))) {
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

struct MPCPartition : impl::MPCPartitionBase<MPCPartition> {
  using MPCPartitionBase::MPCPartitionBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    CostModelOptions options;
    options.latencyWeight = latencyWeight;
    options.bandwidthWeight = bandwidthWeight;
    options.roundLatency = roundLatency;
    options.andGateLatency = andGateLatency;
    options.securityParameter = securityParameter;
    options.unknownLoopIterations = unknownLoopIterations;

    MPCPartitionAnalysis analysis(module, options);
    if (failed(analysis.solve())) {
      signalPassFailure();
      return;
    }
    LLVM_DEBUG(analysis.printSolution(llvm::dbgs()));

    SmallVector<func::FuncOp> funcs;
    module.walk([&](func::FuncOp funcOp) { funcs.push_back(funcOp); });
    for (func::FuncOp funcOp : funcs) {
      const FunctionPartition* part = analysis.getPartition(funcOp);
      if (!part) continue;
      if (failed(rewriteFunction(funcOp, *part))) {
        signalPassFailure();
        return;
      }
    }
  }
};

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
