#include "lib/Dialect/MPC/Transforms/Partition.h"

#include <functional>
#include <utility>

#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionAnalysis.h"
#include "lib/Analysis/MPCPartitionAnalysis/MPCSchemes.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h"
#include "lib/Dialect/MPC/IR/MPCAttributes.h"
#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "lib/Dialect/Secret/IR/SecretDialect.h"
#include "lib/Dialect/Secret/IR/SecretOps.h"
#include "lib/Dialect/Secret/IR/SecretTypes.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallPtrSet.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"           // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"             // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"               // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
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

bool isRegionBranchTerminatorOfParent(Operation* op) {
  Operation* parent = op->getParentOp();
  return isa<RegionBranchTerminatorOpInterface>(op) && parent &&
         isa<RegionBranchOpInterface>(parent);
}

bool isAlreadyConcreteMPCOp(Operation* op) {
  return isa<ConvertOp, ConvertSchemeOp, AssignSchemeOp, InputOp, FromPublicOp,
             RevealOp, secret_sharing::AddOp, secret_sharing::SubOp,
             secret_sharing::MulOp, garbled_circuit::AddOp,
             garbled_circuit::SubOp, garbled_circuit::MulOp,
             garbled_circuit::CmpOp, garbled_circuit::SelectOp,
             garbled_circuit::ShrSIOp>(op);
}

Value emitConversion(OpBuilder& b, Location loc, Value srcVal, Scheme srcScheme,
                     Scheme dstScheme) {
  if (isMPCType(srcVal.getType())) {
    Type dstType =
        getTypeForScheme(unwrapCleartextType(srcVal.getType()), dstScheme);
    return ConvertOp::create(b, loc, dstType, srcVal).getOutput();
  }
  MLIRContext* ctx = b.getContext();
  return ConvertSchemeOp::create(b, loc, srcVal, getSchemeAttr(ctx, srcScheme),
                                 getSchemeAttr(ctx, dstScheme))
      .getOutput();
}

struct ConversionUsage {
  bool usedOutsideGeneric = false;
  SmallPtrSet<Operation*, 2> usingGenerics;
};

LogicalResult annotateFunction(func::FuncOp funcOp,
                               const FunctionPartition& partition) {
  MLIRContext* ctx = funcOp.getContext();

  // Compute where each required `(canonicalValue, dstScheme)` conversion is
  // consumed so we can place `mpc.convert_scheme` inside a `secret.generic`
  // when all uses stay within that single generic, and outside otherwise.
  DenseMap<std::pair<Value, int>, ConversionUsage> convUsage;
  auto recordDemand = [&](Value val, Scheme needScheme, Operation* userOp) {
    Value canon = partition.getCanonicalValue(val);
    auto nativeIt = partition.valueNativeScheme.find(canon);
    if (nativeIt == partition.valueNativeScheme.end()) return;
    if (nativeIt->second == needScheme) return;
    ConversionUsage& usage = convUsage[{canon, static_cast<int>(needScheme)}];
    if (auto genericOp = userOp->getParentOfType<secret::GenericOp>()) {
      usage.usingGenerics.insert(genericOp.getOperation());
    } else {
      usage.usedOutsideGeneric = true;
    }
  };

  for (Operation* op : partition.orderedOps) {
    const OpAssignment& assign = partition.opAssignments.at(op);
    for (auto [m, operand] : llvm::enumerate(op->getOperands())) {
      if (assign.operandSchemes[m].has_value()) {
        recordDemand(operand, *assign.operandSchemes[m], op);
      }
    }
    for (const auto& [capCanon, needScheme] : assign.capturedValueSchemes) {
      recordDemand(capCanon, needScheme, op);
    }
  }
  funcOp.walk([&](Operation* op) {
    if (auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op)) {
      RegionBranchSuccessorMapping operandToInputs;
      regionBranchOp.getSuccessorOperandInputMapping(operandToInputs);
      for (auto& [operand, inputs] : operandToInputs) {
        if (inputs.empty()) continue;
        auto targetIt = partition.valueNativeScheme.find(inputs.front());
        if (targetIt == partition.valueNativeScheme.end()) continue;
        recordDemand(operand->get(), targetIt->second, operand->getOwner());
      }
    } else if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
      for (auto [resIdx, retVal] : llvm::enumerate(returnOp.getOperands())) {
        Value canon = partition.getCanonicalValue(retVal);
        auto nativeIt = partition.valueNativeScheme.find(canon);
        if (nativeIt == partition.valueNativeScheme.end()) continue;
        std::optional<Scheme> reqScheme =
            getSchemeForType(funcOp.getResultTypes()[resIdx]);
        if (!reqScheme) {
          reqScheme = parseSchemeAttr(funcOp.getResultAttrOfType<SchemeAttr>(
              resIdx, MPCDialect::kSchemeAttrName));
        }
        recordDemand(retVal, reqScheme.value_or(nativeIt->second), returnOp);
      }
    }
  });

  // Snapshot top-level ops before mutating the block so newly inserted
  // conversion ops are not revisited.
  SmallVector<Operation*> topLevelOps;
  for (Operation& op : funcOp.front()) {
    topLevelOps.push_back(&op);
  }

  using ValueMap = DenseMap<std::pair<Value, int>, Value>;
  ValueMap outerValueMap;
  SmallVector<std::pair<Value, int>> outerConversionOrder;
  DenseMap<Operation*, SmallVector<std::pair<Value, Scheme>>>
      deferredGenericConversions;
  OpBuilder b(ctx);

  auto genericCapturesCanonical = [&](secret::GenericOp genericOp,
                                      Value canonVal) -> bool {
    for (Value input : genericOp.getInputs()) {
      if (partition.getCanonicalValue(input) == canonVal) return true;
    }
    return false;
  };

  auto registerValueAndConversions = [&](Value origCanonicalVal,
                                         Value valueInScope,
                                         Scheme nativeScheme, Location loc,
                                         ValueMap& activeMap,
                                         secret::GenericOp activeGeneric) {
    activeMap[{origCanonicalVal, static_cast<int>(nativeScheme)}] =
        valueInScope;
    auto convIt = partition.valueConversions.find(origCanonicalVal);
    if (convIt == partition.valueConversions.end()) return;
    for (Scheme dstScheme : convIt->second) {
      if (dstScheme == nativeScheme) continue;
      const ConversionUsage& usage =
          convUsage.lookup({origCanonicalVal, static_cast<int>(dstScheme)});
      if (activeGeneric) {
        if (!usage.usingGenerics.contains(activeGeneric.getOperation())) {
          continue;
        }
      } else {
        if (!usage.usedOutsideGeneric && usage.usingGenerics.size() == 1) {
          auto onlyGeneric =
              cast<secret::GenericOp>(*usage.usingGenerics.begin());
          if (genericCapturesCanonical(onlyGeneric, origCanonicalVal)) {
            deferredGenericConversions[onlyGeneric.getOperation()].push_back(
                {origCanonicalVal, dstScheme});
            continue;
          }
        }
      }
      Value converted =
          emitConversion(b, loc, valueInScope, nativeScheme, dstScheme);
      auto key = std::make_pair(origCanonicalVal, static_cast<int>(dstScheme));
      activeMap[key] = converted;
      if (!activeGeneric) {
        outerConversionOrder.push_back(key);
      }
    }
  };

  auto lookupInScope = [&](Value canon, Scheme scheme,
                           const ValueMap& activeMap) -> Value {
    if (Value v = activeMap.lookup({canon, static_cast<int>(scheme)})) {
      return v;
    }
    return outerValueMap.lookup({canon, static_cast<int>(scheme)});
  };

  DenseMap<std::pair<Value, int>, Value> publicAssignedMap;
  auto getOrCreatePublicAssigned = [&](Value pubVal, Scheme targetScheme,
                                       Location loc) -> Value {
    auto key = std::make_pair(pubVal, static_cast<int>(targetScheme));
    if (Value existing = publicAssignedMap.lookup(key)) return existing;
    OpBuilder::InsertionGuard guard(b);
    if (Operation* defOp = pubVal.getDefiningOp()) {
      b.setInsertionPointAfter(defOp);
    } else {
      auto blockArg = cast<BlockArgument>(pubVal);
      b.setInsertionPointToStart(blockArg.getOwner());
    }
    Value assigned =
        AssignSchemeOp::create(b, loc, pubVal, getSchemeAttr(ctx, targetScheme))
            .getOutput();
    publicAssignedMap[key] = assigned;
    return assigned;
  };

  // 1. Annotate secret function arguments and insert any entry conversions.
  b.setInsertionPointToStart(&funcOp.front());
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    auto schemeIt = partition.valueNativeScheme.find(arg);
    if (schemeIt == partition.valueNativeScheme.end()) continue;

    Scheme nativeScheme = schemeIt->second;
    if (!isMPCType(arg.getType())) {
      funcOp.setArgAttr(idx, MPCDialect::kSchemeAttrName,
                        getSchemeAttr(ctx, nativeScheme));
    }
    registerValueAndConversions(arg, arg, nativeScheme, funcOp.getLoc(),
                                outerValueMap, /*activeGeneric=*/nullptr);
  }

  // 2. Recursively annotate operations across top-level blocks, secret.generic
  // bodies, and RegionBranchOpInterface regions.
  std::function<LogicalResult(ArrayRef<Operation*>, ValueMap&,
                              secret::GenericOp)>
      annotateOps = [&](ArrayRef<Operation*> ops, ValueMap& activeMap,
                        secret::GenericOp activeGeneric) -> LogicalResult {
    for (Operation* op : ops) {
      if (isa<secret::YieldOp>(op) || isRegionBranchTerminatorOfParent(op)) {
        continue;
      }

      if (auto genericOp = dyn_cast<secret::GenericOp>(op)) {
        Block* genericBody = genericOp.getBody();
        SmallVector<Operation*> innerOps;
        for (Operation& innerOp : genericBody->without_terminator()) {
          innerOps.push_back(&innerOp);
        }

        ValueMap innerMap;
        for (auto [argIdx, bodyArg] :
             llvm::enumerate(genericBody->getArguments())) {
          Value outer = genericOp.getOperand(argIdx);
          Value canon = partition.getCanonicalValue(outer);
          auto schemeIt = partition.valueNativeScheme.find(canon);
          if (schemeIt == partition.valueNativeScheme.end()) continue;
          innerMap[{canon, static_cast<int>(schemeIt->second)}] = bodyArg;
        }

        // Emit conversions deferred into this single secret.generic at block
        // entry.
        b.setInsertionPointToStart(genericBody);
        auto defIt = deferredGenericConversions.find(genericOp.getOperation());
        if (defIt != deferredGenericConversions.end()) {
          for (auto [canonVal, dstScheme] : defIt->second) {
            Scheme nativeScheme = partition.valueNativeScheme.at(canonVal);
            Value bodyArg =
                innerMap.lookup({canonVal, static_cast<int>(nativeScheme)});
            if (!bodyArg) {
              return genericOp.emitOpError(
                  "internal error: missing secret.generic block argument for "
                  "deferred conversion");
            }
            Value converted = emitConversion(b, genericOp.getLoc(), bodyArg,
                                             nativeScheme, dstScheme);
            innerMap[{canonVal, static_cast<int>(dstScheme)}] = converted;
          }
        }

        // Make any outer conversions needed inside this generic available as
        // block arguments (when secret-typed) or directly (when ambient).
        for (const auto& key : outerConversionOrder) {
          auto usageIt = convUsage.find(key);
          if (usageIt == convUsage.end() ||
              !usageIt->second.usingGenerics.contains(
                  genericOp.getOperation())) {
            continue;
          }
          if (innerMap.contains(key)) continue;
          Value outerConv = outerValueMap.lookup(key);
          if (!outerConv) continue;
          if (auto secretTy =
                  dyn_cast<secret::SecretType>(outerConv.getType())) {
            genericOp.getInputsMutable().append(outerConv);
            BlockArgument newArg = genericBody->addArgument(
                secretTy.getValueType(), genericOp.getLoc());
            innerMap[key] = newArg;
          } else {
            innerMap[key] = outerConv;
          }
        }

        if (failed(annotateOps(innerOps, innerMap, genericOp))) {
          return failure();
        }

        // Register generic results in outerValueMap and emit any post-generic
        // conversions needed by outside consumers.
        auto yieldOp = cast<secret::YieldOp>(genericBody->getTerminator());
        b.setInsertionPointAfter(genericOp);
        for (auto [resIdx, yieldVal] : llvm::enumerate(yieldOp.getOperands())) {
          Value canon = partition.getCanonicalValue(yieldVal);
          auto schemeIt = partition.valueNativeScheme.find(canon);
          if (schemeIt == partition.valueNativeScheme.end()) continue;
          Scheme nativeScheme = schemeIt->second;
          Value res = genericOp.getResult(resIdx);
          outerValueMap[{canon, static_cast<int>(nativeScheme)}] = res;

          auto convIt = partition.valueConversions.find(canon);
          if (convIt == partition.valueConversions.end()) continue;
          for (Scheme dstScheme : convIt->second) {
            if (dstScheme == nativeScheme) continue;
            if (outerValueMap.contains({canon, static_cast<int>(dstScheme)})) {
              continue;
            }
            const ConversionUsage& usage =
                convUsage.lookup({canon, static_cast<int>(dstScheme)});
            bool usedOutsideThisGeneric =
                usage.usedOutsideGeneric ||
                llvm::any_of(usage.usingGenerics, [&](Operation* g) {
                  return g != genericOp.getOperation();
                });
            if (!usedOutsideThisGeneric) continue;
            Value converted = emitConversion(b, genericOp.getLoc(), res,
                                             nativeScheme, dstScheme);
            auto key = std::make_pair(canon, static_cast<int>(dstScheme));
            outerValueMap[key] = converted;
            outerConversionOrder.push_back(key);
          }
        }
        continue;
      }

      if (auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op)) {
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

        // Register secret region block arguments and insert any conversions on
        // them at block entry.
        for (Region& region : op->getRegions()) {
          if (region.empty()) continue;
          b.setInsertionPointToStart(&region.front());
          for (BlockArgument arg : region.front().getArguments()) {
            auto schemeIt = partition.valueNativeScheme.find(arg);
            if (schemeIt == partition.valueNativeScheme.end()) continue;
            registerValueAndConversions(arg, arg, schemeIt->second,
                                        op->getLoc(), activeMap, activeGeneric);
          }
        }

        // Recursively annotate each region's body in place.
        for (size_t r = 0; r < op->getNumRegions(); ++r) {
          if (failed(annotateOps(regionOrigOps[r], activeMap, activeGeneric))) {
            return failure();
          }
        }

        // Register secret op results and insert any post-op conversions.
        b.setInsertionPointAfter(op);
        for (OpResult res : op->getResults()) {
          auto schemeIt = partition.valueNativeScheme.find(res);
          if (schemeIt == partition.valueNativeScheme.end()) continue;
          registerValueAndConversions(res, res, schemeIt->second, op->getLoc(),
                                      activeMap, activeGeneric);
        }

        // Rewrite all secret forwarding operands (both entry operands on the
        // RegionBranchOp and terminator operands inside its regions) to the
        // scheme of their target equivalence class.
        RegionBranchSuccessorMapping operandToInputs;
        regionBranchOp.getSuccessorOperandInputMapping(operandToInputs);
        for (auto& [operand, inputs] : operandToInputs) {
          if (inputs.empty()) continue;
          auto targetIt = partition.valueNativeScheme.find(inputs.front());
          if (targetIt == partition.valueNativeScheme.end()) continue;
          Scheme targetScheme = targetIt->second;
          Value canonSrc = partition.getCanonicalValue(operand->get());
          Value mappedSrc;
          if (partition.valueNativeScheme.contains(canonSrc)) {
            mappedSrc = lookupInScope(canonSrc, targetScheme, activeMap);
          } else {
            mappedSrc = getOrCreatePublicAssigned(
                operand->get(), targetScheme, operand->getOwner()->getLoc());
          }
          if (!mappedSrc) {
            return operand->getOwner()->emitOpError()
                   << "internal error: missing converted forwarding operand #"
                   << operand->getOperandNumber();
          }
          if (mappedSrc != operand->get()) {
            operand->set(mappedSrc);
          }
        }
        continue;
      }

      if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
        for (auto [resIdx, retVal] : llvm::enumerate(returnOp.getOperands())) {
          Value canon = partition.getCanonicalValue(retVal);
          auto schemeIt = partition.valueNativeScheme.find(canon);
          if (schemeIt == partition.valueNativeScheme.end()) continue;
          std::optional<Scheme> reqScheme =
              getSchemeForType(funcOp.getResultTypes()[resIdx]);
          if (!reqScheme) {
            reqScheme = parseSchemeAttr(funcOp.getResultAttrOfType<SchemeAttr>(
                resIdx, MPCDialect::kSchemeAttrName));
          }
          Scheme targetScheme = reqScheme.value_or(schemeIt->second);
          Value mappedRet = lookupInScope(canon, targetScheme, activeMap);
          if (!mappedRet) {
            return returnOp.emitOpError()
                   << "internal error: missing converted return value #"
                   << resIdx;
          }
          if (mappedRet != retVal) {
            returnOp.setOperand(resIdx, mappedRet);
          }
          if (!isMPCType(funcOp.getResultTypes()[resIdx])) {
            funcOp.setResultAttr(resIdx, MPCDialect::kSchemeAttrName,
                                 getSchemeAttr(ctx, targetScheme));
          }
        }
        continue;
      }

      auto assignIt = partition.opAssignments.find(op);
      if (assignIt == partition.opAssignments.end()) continue;
      const OpAssignment& assign = assignIt->second;

      for (auto [m, operand] : llvm::enumerate(op->getOperands())) {
        if (!assign.operandSchemes[m].has_value()) continue;
        Value canon = partition.getCanonicalValue(operand);
        Value mapped;
        if (partition.valueNativeScheme.contains(canon)) {
          mapped = lookupInScope(canon, *assign.operandSchemes[m], activeMap);
        } else {
          mapped = getOrCreatePublicAssigned(operand, *assign.operandSchemes[m],
                                             op->getLoc());
        }
        if (!mapped) {
          return op->emitOpError()
                 << "internal error: missing converted operand #" << m;
        }
        if (mapped != operand) {
          op->setOperand(m, mapped);
        }
      }

      if (!assign.selectedKernel && assign.scheme.has_value()) {
        Scheme targetScheme = *assign.scheme;
        if (auto padOp = dyn_cast<tensor::PadOp>(op)) {
          auto padYield =
              cast<tensor::YieldOp>(padOp.getRegion().front().getTerminator());
          Value padVal = padYield.getValue();
          Value canon = partition.getCanonicalValue(padVal);
          Value mapped;
          auto capIt = assign.capturedValueSchemes.find(canon);
          if (capIt != assign.capturedValueSchemes.end()) {
            mapped = lookupInScope(canon, capIt->second, activeMap);
          } else if (!isMPCType(padVal.getType()) &&
                     !isa_and_nonnull<AssignSchemeOp>(padVal.getDefiningOp())) {
            mapped =
                getOrCreatePublicAssigned(padVal, targetScheme, padOp.getLoc());
          }
          if (mapped && mapped != padVal) {
            padYield.getValueMutable().set(mapped);
          }
        } else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
          // Only rewrite captured values / body-local public constants inside
          // `linalg.generic` (named linalg ops have self-contained regions that
          // reference only block arguments).
          if (isa<linalg::GenericOp>(op)) {
            Block* linalgBody = linalgOp.getBlock();
            SmallVector<Operation*> bodyOps;
            for (Operation& bodyOp : *linalgBody) {
              bodyOps.push_back(&bodyOp);
            }
            for (Operation* bodyOp : bodyOps) {
              if (isa<arith::ConstantOp, linalg::IndexOp, AssignSchemeOp,
                      FromPublicOp>(bodyOp)) {
                continue;
              }
              for (OpOperand& opd : bodyOp->getOpOperands()) {
                if (isa<arith::ShRSIOp>(bodyOp) && opd.getOperandNumber() == 1)
                  continue;
                Value val = opd.get();
                if (isa<IndexType>(val.getType()) || isMPCType(val.getType()) ||
                    isa_and_nonnull<AssignSchemeOp>(val.getDefiningOp())) {
                  continue;
                }
                if (auto ba = dyn_cast<BlockArgument>(val)) {
                  if (ba.getOwner() == linalgBody) continue;
                }
                Operation* defOp = val.getDefiningOp();
                bool definedInBody = defOp && defOp->getBlock() == linalgBody;
                if (definedInBody && !isa<arith::ConstantOp>(defOp)) {
                  continue;
                }
                Value canon = partition.getCanonicalValue(val);
                Value mapped;
                auto capIt = assign.capturedValueSchemes.find(canon);
                if (capIt != assign.capturedValueSchemes.end()) {
                  mapped = lookupInScope(canon, capIt->second, activeMap);
                  if (!mapped) {
                    return op->emitOpError()
                           << "internal error: missing converted captured "
                              "operand inside linalg.generic";
                  }
                } else {
                  mapped = getOrCreatePublicAssigned(val, targetScheme,
                                                     bodyOp->getLoc());
                }
                if (mapped != val) {
                  opd.set(mapped);
                }
              }
            }
          }
        }
      }

      if (assign.selectedKernel) {
        KernelOp kernel = assign.selectedKernel;
        op->removeAttr(MPCDialect::kKernelCandidatesAttrName);
        op->removeAttr(MPCDialect::kSchemeAttrName);
        op->setAttr(MPCDialect::kKernelAttrName,
                    KernelAttr::get(
                        ctx, FlatSymbolRefAttr::get(kernel.getSymNameAttr())));
      } else if (assign.scheme.has_value() && !isAlreadyConcreteMPCOp(op)) {
        op->removeAttr(MPCDialect::kKernelCandidatesAttrName);
        op->setAttr(MPCDialect::kSchemeAttrName,
                    getSchemeAttr(ctx, *assign.scheme));
      }

      b.setInsertionPointAfter(op);
      for (auto [r, origRes] : llvm::enumerate(op->getResults())) {
        if (!assign.resultSchemes[r].has_value()) continue;
        registerValueAndConversions(origRes, origRes, *assign.resultSchemes[r],
                                    op->getLoc(), activeMap, activeGeneric);
      }
    }
    return success();
  };

  return annotateOps(topLevelOps, outerValueMap, /*activeGeneric=*/nullptr);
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
    options.arithMulComputeLatency = arithMulComputeLatency;
    options.enableActivationCosts = enableActivationCosts;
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
      if (failed(annotateFunction(funcOp, *part))) {
        signalPassFailure();
        return;
      }
    }
  }
};

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
