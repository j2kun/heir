#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionAnalysis.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionSolver.h"
#include "lib/Analysis/MPCPartitionAnalysis/MPCSchemes.h"
#include "lib/Analysis/SecretnessAnalysis/SecretnessAnalysis.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
#include "lib/Dialect/MPC/IR/MPCAttributes.h"
#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "lib/Dialect/Secret/IR/SecretOps.h"
#include "lib/Dialect/Secret/IR/SecretTypes.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingOps.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"                // from @llvm-project
#include "llvm/include/llvm/ADT/EquivalenceClasses.h"      // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/StringMap.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"               // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"             // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"               // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"         // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlow/Utils.h"     // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlowFramework.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"     // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"             // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"           // from @llvm-project
#include "mlir/include/mlir/Interfaces/ControlFlowInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/LoopLikeInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"            // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"   // from @llvm-project
#include "mlir/include/mlir/Transforms/RegionUtils.h"  // from @llvm-project

#define DEBUG_TYPE "mpc-partition"

namespace mlir {
namespace heir {
namespace mpc {

namespace {

// Cap static trip counts so loop-weighted costs stay well within double
// precision for the ILP big-M calculations.
constexpr uint64_t kMaxStaticTripCount = 1000000ULL;

// Activation IDs registered on `PartitionProblem::activations` when
// `CostModelOptions::enableActivationCosts` is true.
constexpr int kActArithMT = 0;
constexpr int kActYao = 1;
constexpr int kActA2Y = 2;
constexpr int kActY2A = 3;

Cost scaleCost(Cost c, double bwWeight, double latWeight) {
  return {c.bandwidth * bwWeight, c.latency * latWeight, c.compute * bwWeight};
}

std::vector<int> getConversionActivationIds(Scheme from, Scheme to,
                                            const CostModelOptions& options) {
  if (!options.enableActivationCosts || from == to) return {};
  if (from == Scheme::kSecretSharing && to == Scheme::kGarbledCircuit) {
    return {kActYao, kActA2Y};
  }
  return {kActYao, kActY2A};
}

std::vector<int> getBuiltinActivationIds(Operation* op, Scheme scheme,
                                         bool hasPublicOperand,
                                         const CostModelOptions& options) {
  if (!options.enableActivationCosts) return {};
  if (scheme == Scheme::kSecretSharing) {
    if (!hasPublicOperand && isa<arith::MulIOp, secret_sharing::MulOp>(op)) {
      return {kActArithMT};
    }
    return {};
  }
  if (scheme == Scheme::kGarbledCircuit) {
    return {kActYao};
  }
  return {};
}

double getLoopIterationCount(Operation* op, double unknownLoopIterations) {
  if (auto loopLike = dyn_cast<LoopLikeOpInterface>(op)) {
    if (std::optional<APInt> tripCount = loopLike.getStaticTripCount()) {
      return static_cast<double>(
          tripCount->getLimitedValue(kMaxStaticTripCount));
    }
  }
  return unknownLoopIterations;
}

// Returns the product of trip counts of all repetitive regions enclosing
// `region` (including `region` itself when its parent marks it repetitive).
double getExecutionWeight(Region* region, double unknownLoopIterations) {
  if (!region) return 1.0;
  double weight = 1.0;
  Operation* parentOp = region->getParentOp();
  Region* rep = nullptr;
  if (auto rb = dyn_cast_or_null<RegionBranchOpInterface>(parentOp)) {
    if (rb.isRepetitiveRegion(region->getRegionNumber())) {
      rep = region;
    } else {
      rep = getEnclosingRepetitiveRegion(parentOp);
    }
  } else if (parentOp) {
    rep = getEnclosingRepetitiveRegion(parentOp);
  }
  for (; rep; rep = getEnclosingRepetitiveRegion(rep->getParentOp())) {
    weight *= getLoopIterationCount(rep->getParentOp(), unknownLoopIterations);
  }
  return weight;
}

// Forward declaration for loop-carried analysis.
bool isAcyclicForwardEdge(RegionBranchOpInterface regionBranchOp,
                          OpOperand* operand, Value target);

struct LoopCarriedSets {
  DenseSet<Operation*> ops;
  DenseSet<Value> values;
};

// Computes the operations and SSA values inside repetitive loop `loopOp` that
// lie on a loop-carried dataflow cycle (reachable forward from a backedge
// iter_arg AND able to reach a backedge yield operand). Operations/values
// outside this set are independent across iterations and execute in parallel in
// a single circuit layer (1x makespan latency, tripCount x bandwidth/compute).
LoopCarriedSets computeLoopCarriedSets(RegionBranchOpInterface loopOp) {
  RegionBranchSuccessorMapping operandToInputs;
  loopOp.getSuccessorOperandInputMapping(operandToInputs);

  SmallVector<Value> fwdWorklist;
  SmallVector<Value> bwdWorklist;
  DenseSet<Value> fwdVals;
  DenseSet<Operation*> fwdOps;
  DenseSet<Value> bwdVals;
  DenseSet<Operation*> bwdOps;

  for (auto& [opd, targets] : operandToInputs) {
    for (Value target : targets) {
      if (!isAcyclicForwardEdge(loopOp, opd, target)) {
        if (fwdVals.insert(target).second) fwdWorklist.push_back(target);
        if (bwdVals.insert(opd->get()).second)
          bwdWorklist.push_back(opd->get());
      }
    }
  }

  Operation* loopOpPtr = loopOp.getOperation();
  while (!fwdWorklist.empty()) {
    Value cur = fwdWorklist.pop_back_val();
    for (OpOperand& use : cur.getUses()) {
      Operation* user = use.getOwner();
      if (!loopOpPtr->isAncestor(user) || user == loopOpPtr) continue;
      fwdOps.insert(user);

      if (auto genericOp = dyn_cast<secret::GenericOp>(user)) {
        if (use.getOperandNumber() < genericOp.getBody()->getNumArguments()) {
          Value arg = genericOp.getBody()->getArgument(use.getOperandNumber());
          if (fwdVals.insert(arg).second) fwdWorklist.push_back(arg);
        }
        continue;
      }
      if (auto yieldOp = dyn_cast<secret::YieldOp>(user)) {
        if (auto parentGen = dyn_cast<secret::GenericOp>(user->getParentOp())) {
          if (loopOpPtr->isAncestor(parentGen.getOperation()) &&
              parentGen.getOperation() != loopOpPtr) {
            fwdOps.insert(parentGen.getOperation());
            Value res = parentGen.getResult(use.getOperandNumber());
            if (fwdVals.insert(res).second) fwdWorklist.push_back(res);
          }
        }
        continue;
      }
      if (auto innerRb = dyn_cast<RegionBranchOpInterface>(user)) {
        RegionBranchSuccessorMapping innerMap;
        innerRb.getSuccessorOperandInputMapping(innerMap);
        auto it = innerMap.find(&use);
        if (it != innerMap.end()) {
          for (Value t : it->second) {
            if (fwdVals.insert(t).second) fwdWorklist.push_back(t);
          }
        }
        continue;
      }
      if (auto parentRb =
              dyn_cast_or_null<RegionBranchOpInterface>(user->getParentOp())) {
        if (isa<RegionBranchTerminatorOpInterface>(user) &&
            parentRb.getOperation() != loopOpPtr &&
            loopOpPtr->isAncestor(parentRb.getOperation())) {
          fwdOps.insert(parentRb.getOperation());
          RegionBranchSuccessorMapping innerMap;
          parentRb.getSuccessorOperandInputMapping(innerMap);
          auto it = innerMap.find(&use);
          if (it != innerMap.end()) {
            for (Value t : it->second) {
              if (fwdVals.insert(t).second) fwdWorklist.push_back(t);
            }
          }
          continue;
        }
      }
      for (Value res : user->getResults()) {
        if (fwdVals.insert(res).second) fwdWorklist.push_back(res);
      }
    }
  }

  while (!bwdWorklist.empty()) {
    Value cur = bwdWorklist.pop_back_val();
    if (Operation* def = cur.getDefiningOp()) {
      if (!loopOpPtr->isAncestor(def) || def == loopOpPtr) continue;
      bwdOps.insert(def);
      if (auto genericOp = dyn_cast<secret::GenericOp>(def)) {
        auto yieldOp =
            cast<secret::YieldOp>(genericOp.getBody()->getTerminator());
        Value yv = yieldOp.getOperand(cast<OpResult>(cur).getResultNumber());
        if (bwdVals.insert(yv).second) bwdWorklist.push_back(yv);
      } else if (auto innerRb = dyn_cast<RegionBranchOpInterface>(def)) {
        RegionBranchSuccessorMapping innerMap;
        innerRb.getSuccessorOperandInputMapping(innerMap);
        for (auto& [opd, targets] : innerMap) {
          if (llvm::is_contained(targets, cur)) {
            if (bwdVals.insert(opd->get()).second) {
              bwdWorklist.push_back(opd->get());
            }
          }
        }
      } else {
        for (Value opd : def->getOperands()) {
          if (bwdVals.insert(opd).second) bwdWorklist.push_back(opd);
        }
      }
    } else if (auto ba = dyn_cast<BlockArgument>(cur)) {
      Operation* ownerOp = ba.getOwner()->getParentOp();
      if (!ownerOp || ownerOp == loopOpPtr || !loopOpPtr->isAncestor(ownerOp)) {
        continue;
      }
      bwdOps.insert(ownerOp);
      if (auto genericOp = dyn_cast<secret::GenericOp>(ownerOp)) {
        Value opd = genericOp.getOperand(ba.getArgNumber());
        if (bwdVals.insert(opd).second) bwdWorklist.push_back(opd);
      } else if (auto innerRb = dyn_cast<RegionBranchOpInterface>(ownerOp)) {
        RegionBranchSuccessorMapping innerMap;
        innerRb.getSuccessorOperandInputMapping(innerMap);
        for (auto& [opd, targets] : innerMap) {
          if (llvm::is_contained(targets, cur)) {
            if (bwdVals.insert(opd->get()).second) {
              bwdWorklist.push_back(opd->get());
            }
          }
        }
      }
    }
  }

  LoopCarriedSets result;
  for (Operation* op : fwdOps) {
    if (bwdOps.contains(op)) result.ops.insert(op);
  }
  for (Value v : fwdVals) {
    if (bwdVals.contains(v)) result.values.insert(v);
  }
  return result;
}

double getOpLatencyWeight(
    Operation* op, double unknownLoopIterations,
    DenseMap<Operation*, LoopCarriedSets>& loopCarriedCache) {
  double weight = 1.0;
  for (Region* rep = getEnclosingRepetitiveRegion(op); rep;
       rep = getEnclosingRepetitiveRegion(rep->getParentOp())) {
    Operation* loopOpPtr = rep->getParentOp();
    auto rb = dyn_cast_or_null<RegionBranchOpInterface>(loopOpPtr);
    if (!rb) continue;
    auto it = loopCarriedCache.find(loopOpPtr);
    if (it == loopCarriedCache.end()) {
      it = loopCarriedCache.try_emplace(loopOpPtr, computeLoopCarriedSets(rb))
               .first;
    }
    if (it->second.ops.contains(op)) {
      weight *= getLoopIterationCount(loopOpPtr, unknownLoopIterations);
    }
  }
  return weight;
}

double getValueLatencyWeight(
    Value val, Region* region, double unknownLoopIterations,
    DenseMap<Operation*, LoopCarriedSets>& loopCarriedCache) {
  if (!region) return 1.0;
  double weight = 1.0;
  Operation* parentOp = region->getParentOp();
  Region* rep = nullptr;
  if (auto rb = dyn_cast_or_null<RegionBranchOpInterface>(parentOp)) {
    if (rb.isRepetitiveRegion(region->getRegionNumber())) {
      rep = region;
    } else {
      rep = getEnclosingRepetitiveRegion(parentOp);
    }
  } else if (parentOp) {
    rep = getEnclosingRepetitiveRegion(parentOp);
  }
  for (; rep; rep = getEnclosingRepetitiveRegion(rep->getParentOp())) {
    Operation* loopOpPtr = rep->getParentOp();
    auto rb = dyn_cast_or_null<RegionBranchOpInterface>(loopOpPtr);
    if (!rb) continue;
    auto it = loopCarriedCache.find(loopOpPtr);
    if (it == loopCarriedCache.end()) {
      it = loopCarriedCache.try_emplace(loopOpPtr, computeLoopCarriedSets(rb))
               .first;
    }
    if (it->second.values.contains(val)) {
      weight *= getLoopIterationCount(loopOpPtr, unknownLoopIterations);
    }
  }
  return weight;
}

// Represents a supported signless integer scalar or statically shaped ranked
// tensor cleartext type.
struct CleartextIntInfo {
  unsigned bitWidth = 0;
  int64_t numElements = 1;
  bool isTensor = false;
};

std::optional<CleartextIntInfo> getCleartextIntInfo(Type type) {
  Type unwrapped = unwrapCleartextType(type);
  if (auto intTy = dyn_cast<IntegerType>(unwrapped)) {
    if (!intTy.isSignless()) return std::nullopt;
    return CleartextIntInfo{intTy.getWidth(), 1, false};
  }
  if (auto tensorTy = dyn_cast<RankedTensorType>(unwrapped)) {
    if (!tensorTy.hasStaticShape()) return std::nullopt;
    auto elemInt = dyn_cast<IntegerType>(tensorTy.getElementType());
    if (!elemInt || !elemInt.isSignless()) return std::nullopt;
    return CleartextIntInfo{elemInt.getWidth(), tensorTy.getNumElements(),
                            true};
  }
  return std::nullopt;
}

// Returns the compile-time constant shift amount of `arith.shrsi` if it is a
// non-negative integer (scalar or splat tensor) strictly less than the element
// bitwidth, or nullopt otherwise.
std::optional<int64_t> getConstantShiftAmount(Operation* op) {
  auto shrsi = dyn_cast<arith::ShRSIOp>(op);
  if (!shrsi) return std::nullopt;
  auto info = getCleartextIntInfo(shrsi.getLhs().getType());
  if (!info) return std::nullopt;
  Attribute attr;
  if (!matchPattern(shrsi.getRhs(), m_Constant(&attr))) return std::nullopt;
  APInt val;
  if (auto intAttr = dyn_cast<IntegerAttr>(attr)) {
    val = intAttr.getValue();
  } else if (auto denseAttr = dyn_cast<DenseIntElementsAttr>(attr)) {
    if (!denseAttr.isSplat()) return std::nullopt;
    val = denseAttr.getSplatValue<APInt>();
  } else {
    return std::nullopt;
  }
  if (val.isNegative()) return std::nullopt;
  int64_t shift = val.getSExtValue();
  if (shift < 0 || shift >= static_cast<int64_t>(info->bitWidth)) {
    return std::nullopt;
  }
  return shift;
}

bool isPublicOriginated(Value v) {
  Operation* def = v.getDefiningOp();
  return def && isa<AssignSchemeOp, FromPublicOp, arith::ConstantOp>(def);
}

bool isStructuralTensorOp(Operation* op) {
  return isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::ReshapeOp,
             tensor::ExtractSliceOp, tensor::InsertSliceOp, tensor::ExtractOp,
             tensor::InsertOp, tensor::SplatOp, tensor::FromElementsOp,
             tensor::PadOp>(op);
}

bool isTensorDataOperand(Operation* op, unsigned idx) {
  if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::ReshapeOp,
          tensor::ExtractSliceOp, tensor::ExtractOp, tensor::SplatOp,
          tensor::PadOp>(op)) {
    return idx == 0;
  }
  if (isa<tensor::InsertSliceOp, tensor::InsertOp>(op)) {
    return idx == 0 || idx == 1;
  }
  if (isa<tensor::FromElementsOp>(op)) {
    return true;
  }
  return false;
}

bool isBuiltinArithOp(Operation& op) {
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::CmpIOp,
             arith::SelectOp, arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp,
             arith::MinUIOp, arith::ShRSIOp>(op);
}

bool builtinSupportsScheme(Operation& targetOp, Scheme scheme) {
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(targetOp)) {
    return true;
  }
  if (isa<arith::CmpIOp, arith::SelectOp, arith::MaxSIOp, arith::MinSIOp,
          arith::MaxUIOp, arith::MinUIOp>(targetOp)) {
    return scheme == Scheme::kGarbledCircuit;
  }
  if (isa<arith::ShRSIOp>(targetOp)) {
    return scheme == Scheme::kGarbledCircuit &&
           getConstantShiftAmount(&targetOp).has_value();
  }
  if (isa<secret_sharing::AddOp, secret_sharing::SubOp, secret_sharing::MulOp>(
          targetOp)) {
    return scheme == Scheme::kSecretSharing;
  }
  if (isa<garbled_circuit::AddOp, garbled_circuit::SubOp,
          garbled_circuit::MulOp, garbled_circuit::CmpOp,
          garbled_circuit::SelectOp, garbled_circuit::ShrSIOp>(targetOp)) {
    return scheme == Scheme::kGarbledCircuit;
  }
  return false;
}

unsigned getOpBitWidth(Operation* op) {
  if (isa<arith::CmpIOp, garbled_circuit::CmpOp>(op)) {
    auto info = getCleartextIntInfo(op->getOperand(0).getType());
    return info ? info->bitWidth : 32;
  }
  if (op->getNumResults() > 0) {
    auto info = getCleartextIntInfo(op->getResult(0).getType());
    if (info) return info->bitWidth;
  }
  if (op->getNumOperands() > 0) {
    auto info = getCleartextIntInfo(op->getOperand(0).getType());
    if (info) return info->bitWidth;
  }
  return 32;
}

int64_t getOpNumElements(Operation* op) {
  if (isa<arith::CmpIOp, garbled_circuit::CmpOp>(op)) {
    auto info = getCleartextIntInfo(op->getOperand(0).getType());
    return info ? info->numElements : 1;
  }
  if (op->getNumResults() > 0) {
    auto info = getCleartextIntInfo(op->getResult(0).getType());
    if (info) return info->numElements;
  }
  if (op->getNumOperands() > 0) {
    auto info = getCleartextIntInfo(op->getOperand(0).getType());
    if (info) return info->numElements;
  }
  return 1;
}

// Estimates the bandwidth, critical-path makespan latency, additive compute,
// and triggered protocol activations of an `mpc.kernel` or a
// `linalg::LinalgOp`.
struct KernelCostInfo {
  Cost cost;
  std::vector<int> activationIds;
};

// Computes the per-invocation cost and activation set of running `linalgOp` in
// `scheme`. Returns std::nullopt if `scheme` cannot implement all secret ops
// in `linalgOp`'s payload, or if `linalgOp` has dynamic loop bounds.
std::optional<KernelCostInfo> estimateLinalgOpCost(
    linalg::LinalgOp linalgOp, Scheme scheme,
    const DenseSet<Value>& outerSecretVals, const CostModelOptions& options) {
  SmallVector<int64_t> loopRanges = linalgOp.getStaticLoopRanges();
  SmallVector<utils::IteratorType> iterTypes = linalgOp.getIteratorTypesArray();
  if (loopRanges.size() != iterTypes.size()) return std::nullopt;

  double totalVolume = 1.0;
  double reductionVolume = 1.0;
  for (auto [range, iterTy] : llvm::zip(loopRanges, iterTypes)) {
    if (ShapedType::isDynamic(range) || range < 0) return std::nullopt;
    totalVolume *= static_cast<double>(range);
    if (iterTy == utils::IteratorType::reduction) {
      reductionVolume *= static_cast<double>(range);
    }
  }

  Block* body = linalgOp.getBlock();
  if (!body) return std::nullopt;
  auto yieldOp = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yieldOp) return std::nullopt;

  const unsigned numInputs = linalgOp.getNumDpsInputs();
  const unsigned numInits = linalgOp.getNumDpsInits();

  // Track which values inside the body carry genuine secrets (as opposed to
  // public constants or public-originated inputs like plaintext ML weights).
  DenseSet<Value> bodySecretVals;
  for (unsigned i = 0; i < body->getNumArguments(); ++i) {
    Value outerOpd = linalgOp->getOperand(i);
    if (outerSecretVals.contains(outerOpd) && !isPublicOriginated(outerOpd)) {
      bodySecretVals.insert(body->getArgument(i));
    }
  }
  visitUsedValuesDefinedAbove(linalgOp->getRegion(0), [&](OpOperand* use) {
    Value v = use->get();
    if (outerSecretVals.contains(v) && !isPublicOriginated(v)) {
      bodySecretVals.insert(v);
    }
  });

  // Propagate secretness across the body (twice so reduction-accumulated `outs`
  // block arguments become secret after iteration 0 when fed a secret update).
  for (int pass = 0; pass < 2; ++pass) {
    for (Operation& bodyOp : body->without_terminator()) {
      bool anySecret = llvm::any_of(bodyOp.getOperands(), [&](Value v) {
        return bodySecretVals.contains(v);
      });
      if (!anySecret) continue;
      for (Value res : bodyOp.getResults()) {
        bodySecretVals.insert(res);
      }
    }
    if (reductionVolume > 1.0) {
      for (unsigned r = 0; r < numInits && r < yieldOp.getNumOperands(); ++r) {
        if (bodySecretVals.contains(yieldOp.getOperand(r))) {
          bodySecretVals.insert(body->getArgument(numInputs + r));
        }
      }
    }
  }

  // Identify body operations on a reduction-carried cycle (forward reachable
  // from an `outs` accumulator block arg AND backward reachable from a
  // `linalg.yield` operand). Independent ops (like `muli` in conv2d/matmul)
  // keep 1x makespan latency even when the loop has reduction dimensions.
  DenseSet<Operation*> reductionCarriedOps;
  if (reductionVolume > 1.0) {
    DenseSet<Value> fwdVals;
    DenseSet<Operation*> fwdOps;
    SmallVector<Value> worklist;
    for (unsigned r = 0; r < numInits; ++r) {
      Value outArg = body->getArgument(numInputs + r);
      if (fwdVals.insert(outArg).second) worklist.push_back(outArg);
    }
    while (!worklist.empty()) {
      Value cur = worklist.pop_back_val();
      for (OpOperand& use : cur.getUses()) {
        Operation* user = use.getOwner();
        if (user->getBlock() != body || user == yieldOp) continue;
        fwdOps.insert(user);
        for (Value res : user->getResults()) {
          if (fwdVals.insert(res).second) worklist.push_back(res);
        }
      }
    }
    DenseSet<Value> bwdVals;
    DenseSet<Operation*> bwdOps;
    for (Value yv : yieldOp.getOperands()) {
      if (bwdVals.insert(yv).second) worklist.push_back(yv);
    }
    while (!worklist.empty()) {
      Value cur = worklist.pop_back_val();
      if (Operation* def = cur.getDefiningOp()) {
        if (def->getBlock() != body) continue;
        bwdOps.insert(def);
        for (Value opd : def->getOperands()) {
          if (bwdVals.insert(opd).second) worklist.push_back(opd);
        }
      }
    }
    for (Operation* op : fwdOps) {
      if (bwdOps.contains(op)) reductionCarriedOps.insert(op);
    }
  }

  DenseMap<Value, double> readyTime;
  for (BlockArgument arg : body->getArguments()) {
    readyTime[arg] = 0.0;
  }

  double totalBandwidth = 0.0;
  double totalCompute = 0.0;
  double maxLatency = 0.0;
  DenseSet<int> actSet;

  for (Operation& bodyOp : body->without_terminator()) {
    if (isa<AssignSchemeOp, FromPublicOp>(bodyOp)) {
      continue;
    }
    bool touchesSecret =
        llvm::any_of(bodyOp.getOperands(),
                     [&](Value v) { return bodySecretVals.contains(v); }) ||
        llvm::any_of(bodyOp.getResults(),
                     [&](Value v) { return bodySecretVals.contains(v); }) ||
        llvm::any_of(bodyOp.getOperandTypes(), isMPCType) ||
        llvm::any_of(bodyOp.getResultTypes(), isMPCType);
    if (!touchesSecret) {
      // Purely public body op (e.g. `arith.constant`, `linalg.index`).
      continue;
    }

    if (!builtinSupportsScheme(bodyOp, scheme)) {
      return std::nullopt;
    }

    bool hasPublicOperand = false;
    if (isa<arith::MulIOp, secret_sharing::MulOp>(bodyOp)) {
      hasPublicOperand = llvm::any_of(bodyOp.getOperands(), [&](Value v) {
        return !bodySecretVals.contains(v);
      });
    }

    unsigned bw = getOpBitWidth(&bodyOp);
    Cost opCost =
        getBuiltinOpCost(&bodyOp, scheme, bw, options, hasPublicOperand);
    std::vector<int> opActs =
        getBuiltinActivationIds(&bodyOp, scheme, hasPublicOperand, options);
    for (int a : opActs) actSet.insert(a);

    double latScale =
        reductionCarriedOps.contains(&bodyOp) ? reductionVolume : 1.0;
    double start = 0.0;
    for (Value operand : bodyOp.getOperands()) {
      auto it = readyTime.find(operand);
      if (it != readyTime.end()) {
        start = std::max(start, it->second);
      }
    }
    double end = start + opCost.latency * latScale;
    totalBandwidth += opCost.bandwidth * totalVolume;
    totalCompute += opCost.compute * totalVolume;
    maxLatency = std::max(maxLatency, end);
    for (Value result : bodyOp.getResults()) {
      readyTime[result] = end;
    }
  }

  std::vector<int> acts(actSet.begin(), actSet.end());
  std::sort(acts.begin(), acts.end());
  return KernelCostInfo{Cost{totalBandwidth, maxLatency, totalCompute},
                        std::move(acts)};
}

KernelCostInfo estimateKernelCost(KernelOp kernel,
                                  const CostModelOptions& options) {
  Block& body = kernel.getBody().front();
  DenseMap<Value, double> readyTime;
  DenseSet<Value> secretVals;
  for (BlockArgument arg : body.getArguments()) {
    readyTime[arg] = 0.0;
    if (isMPCType(arg.getType())) secretVals.insert(arg);
  }

  double totalBandwidth = 0.0;
  double totalCompute = 0.0;
  double maxLatency = 0.0;
  DenseSet<int> actSet;

  for (Operation& bodyOp : body.without_terminator()) {
    Cost opCost{0.0, 0.0, 0.0};
    std::vector<int> opActs;
    if (auto convOp = dyn_cast<ConvertOp>(bodyOp)) {
      auto src = getSchemeForType(convOp.getInput().getType());
      auto dst = getSchemeForType(convOp.getOutput().getType());
      auto info = getCleartextIntInfo(convOp.getInput().getType());
      if (src && dst && info) {
        opCost =
            scaleCost(getConversionCost(*src, *dst, info->bitWidth, options),
                      static_cast<double>(info->numElements), 1.0);
        opActs = getConversionActivationIds(*src, *dst, options);
      }
    } else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(bodyOp)) {
      std::optional<Scheme> linalgScheme;
      for (Type ty : linalgOp->getResultTypes()) {
        if (auto s = getSchemeForType(ty)) {
          linalgScheme = s;
          break;
        }
      }
      if (linalgScheme) {
        if (auto info = estimateLinalgOpCost(linalgOp, *linalgScheme,
                                             secretVals, options)) {
          opCost = info->cost;
          opActs = std::move(info->activationIds);
        }
      }
    } else if (isa<secret_sharing::AddOp, secret_sharing::SubOp,
                   secret_sharing::MulOp>(bodyOp)) {
      double elems = static_cast<double>(getOpNumElements(&bodyOp));
      bool hasPub = llvm::any_of(bodyOp.getOperands(), isPublicOriginated);
      opCost =
          scaleCost(getBuiltinOpCost(&bodyOp, Scheme::kSecretSharing,
                                     getOpBitWidth(&bodyOp), options, hasPub),
                    elems, 1.0);
      opActs = getBuiltinActivationIds(&bodyOp, Scheme::kSecretSharing, hasPub,
                                       options);
    } else if (isa<garbled_circuit::AddOp, garbled_circuit::SubOp,
                   garbled_circuit::MulOp, garbled_circuit::CmpOp,
                   garbled_circuit::SelectOp, garbled_circuit::ShrSIOp>(
                   bodyOp)) {
      double elems = static_cast<double>(getOpNumElements(&bodyOp));
      opCost = scaleCost(getBuiltinOpCost(&bodyOp, Scheme::kGarbledCircuit,
                                          getOpBitWidth(&bodyOp), options),
                         elems, 1.0);
      opActs = getBuiltinActivationIds(&bodyOp, Scheme::kGarbledCircuit,
                                       /*hasPublicOperand=*/false, options);
    }
    for (int a : opActs) actSet.insert(a);

    double start = 0.0;
    for (Value operand : bodyOp.getOperands()) {
      auto it = readyTime.find(operand);
      if (it != readyTime.end()) {
        start = std::max(start, it->second);
      }
    }
    double end = start + opCost.latency;
    totalBandwidth += opCost.bandwidth;
    totalCompute += opCost.compute;
    maxLatency = std::max(maxLatency, end);
    for (Value result : bodyOp.getResults()) {
      readyTime[result] = end;
      if (isMPCType(result.getType()) && !isPublicOriginated(result)) {
        secretVals.insert(result);
      }
    }
  }

  std::vector<int> acts(actSet.begin(), actSet.end());
  std::sort(acts.begin(), acts.end());
  return {Cost{totalBandwidth, maxLatency, totalCompute}, std::move(acts)};
}

bool functionTouchesSecretsOrMPC(func::FuncOp funcOp,
                                 const DataFlowSolver& solver) {
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    if (isSecret(arg, &solver) || isMPCType(arg.getType()) ||
        isa<secret::SecretType>(arg.getType()) ||
        funcOp.getArgAttr(idx, MPCDialect::kSchemeAttrName) ||
        funcOp.getArgAttr(idx, MPCDialect::kPartyAttrName)) {
      return true;
    }
  }
  for (unsigned resIdx = 0; resIdx < funcOp.getNumResults(); ++resIdx) {
    if (funcOp.getResultAttr(resIdx, MPCDialect::kSchemeAttrName) ||
        funcOp.getResultAttr(resIdx, MPCDialect::kPartyAttrName)) {
      return true;
    }
  }
  bool found = false;
  funcOp.walk([&](Operation* op) {
    if (isa<secret::GenericOp, ConvertSchemeOp, AssignSchemeOp, InputOp,
            FromPublicOp, RevealOp>(op) ||
        op->hasAttr(MPCDialect::kKernelAttrName) ||
        op->hasAttr(MPCDialect::kKernelCandidatesAttrName) ||
        op->hasAttr(MPCDialect::kSchemeAttrName)) {
      found = true;
      return WalkResult::interrupt();
    }
    for (Type ty : op->getResultTypes()) {
      if (isMPCType(ty) || isa<secret::SecretType>(ty)) {
        found = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return found;
}

bool isRegionBranchTerminatorOfParent(Operation& op) {
  Operation* parent = op.getParentOp();
  return isa<RegionBranchTerminatorOpInterface>(op) && parent &&
         isa<RegionBranchOpInterface>(parent);
}

// Determines whether a forwarding edge from `operand` to `target` within
// `regionBranchOp` is acyclic for timestamp scheduling (true) or a loop
// backedge (false).
bool isAcyclicForwardEdge(RegionBranchOpInterface regionBranchOp,
                          OpOperand* operand, Value target) {
  Operation* owner = operand->getOwner();
  // Entry from parent op into a region or straight to an op result.
  if (owner == regionBranchOp.getOperation()) return true;
  // Exit from a region terminator to a result of `regionBranchOp`.
  if (isa<OpResult>(target)) return true;
  // Branch between regions of `regionBranchOp`: forward region index order
  // (e.g. scf.while before -> after) is acyclic; self-loops and backward
  // region jumps (e.g. scf.for yield, scf.while after -> before) are backedges.
  auto targetArg = cast<BlockArgument>(target);
  unsigned srcRegionIdx = owner->getParentRegion()->getRegionNumber();
  unsigned dstRegionIdx = targetArg.getOwner()->getParent()->getRegionNumber();
  return srcRegionIdx < dstRegionIdx;
}

}  // namespace

Cost getConversionCost(Scheme from, Scheme to, unsigned bitWidth,
                       const CostModelOptions& options) {
  if (from == to) return {0.0, 0.0, 0.0};
  const double n = static_cast<double>(bitWidth);
  const double lambda = static_cast<double>(options.securityParameter);
  if (from == Scheme::kSecretSharing && to == Scheme::kGarbledCircuit) {
    // Calibrated against upstream ABY `PutA2YGate`:
    //   Setup:  (N - 1) half-gate ANDs (2*lambda*(N - 1)) + N OTs (lambda*N)
    //   Online: server keys + OT response (3*lambda*N)
    //   Total:  6*lambda*N - 2*lambda bits (exact within 0.1% across i8..i64),
    //   1 interactive round on the critical path, plus adder garbling/eval +
    //   conversion CPU work.
    double ands = bitWidth > 1 ? (n - 1.0) : 0.0;
    double bw =
        bitWidth > 1 ? (6.0 * lambda * n - 2.0 * lambda) : (4.0 * lambda);
    double compute =
        options.andGateLatency * ands + options.a2yComputeLatency * n;
    return {bw, options.roundLatency, compute};
  }
  // Calibrated against upstream ABY `PutY2AGate(x, bc)` (`Y -> B -> A`):
  //   Setup:  N correlated OTs for B2A (lambda * N bits)
  //   Online: masked OT payload + Y2B opening (2*N^2 + N bits)
  //   Total:  (lambda + 2*N + 1)*N bits (0.0% error across i8..i64),
  //   2 interactive rounds (Y->B then B->A) on the critical path.
  double bw = (lambda + 2.0 * n + 1.0) * n;
  double compute = options.y2aComputeLatency * n;
  return {bw, 2.0 * options.roundLatency, compute};
}

Cost getBuiltinOpCost(Operation* op, Scheme scheme, unsigned bitWidth,
                      const CostModelOptions& options, bool hasPublicOperand) {
  const double n = static_cast<double>(bitWidth);
  const double lambda = static_cast<double>(options.securityParameter);

  if (isa<arith::AddIOp, arith::SubIOp, secret_sharing::AddOp,
          secret_sharing::SubOp, garbled_circuit::AddOp,
          garbled_circuit::SubOp>(op)) {
    if (scheme == Scheme::kSecretSharing) {
      // Addition and subtraction on additive shares are purely local.
      return {0.0, 0.0, 0.0};
    }
    // ABY ripple-carry adder/subtractor: exactly (N - 1) non-free AND gates
    // (0 ANDs for i1 XOR), 2*lambda bits per half-gate AND.
    double ands = bitWidth > 1 ? (n - 1.0) : 0.0;
    return {2.0 * lambda * ands, 0.0, options.andGateLatency * ands};
  }

  if (isa<arith::MulIOp, secret_sharing::MulOp, garbled_circuit::MulOp>(op)) {
    if (scheme == Scheme::kSecretSharing) {
      if (hasPublicOperand) {
        // Multiplying an additive share by a public value (`PutMULCONSTGate`)
        // is local with zero triples and zero rounds.
        return {0.0, 0.0, 0.0};
      }
      // Calibrated against upstream ABY OT-based Beaver triple (`MT_OT`):
      //   Setup:  2*N correlated OTs transferring (2*lambda + 2*N)*N bits
      //   Online: Beaver opening transferring 4*N bits in 1 online round
      //   Total:  (2*lambda + 2*N + 4)*N bits (0.0% error across i8..i64).
      double bw = (2.0 * lambda + 2.0 * n + 4.0) * n;
      double compute = options.arithMulComputeLatency * n;
      return {bw, options.roundLatency, compute};
    }
    // Calibrated against upstream ABY `BooleanCircuit::PutMulGate`:
    //   Exact non-free AND gate count = (3*N^2 - 3*N + 2) / 2
    //   (i1=1, i8=85, i16=361, i32=1489, i64=6049), 2*lambda bits per AND gate.
    double ands = bitWidth == 1 ? 1.0 : (1.5 * n * n - 1.5 * n + 1.0);
    return {2.0 * lambda * ands, 0.0, options.andGateLatency * ands};
  }

  if (isa<arith::CmpIOp, garbled_circuit::CmpOp, arith::SelectOp,
          garbled_circuit::SelectOp>(op)) {
    // ABY comparator (`PutGTGate`/`PutEQGate`) and multiplexer (`PutMUXGate`):
    // exactly N non-free AND gates, 2*lambda bits per AND gate.
    return {2.0 * lambda * n, 0.0, options.andGateLatency * n};
  }

  if (isa<arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp>(op)) {
    // Lowered as `cmp` (N ANDs) + `select` (N ANDs) = 2*N non-free AND gates.
    return {4.0 * lambda * n, 0.0, 2.0 * options.andGateLatency * n};
  }

  if (isa<arith::ShRSIOp, garbled_circuit::ShrSIOp>(op)) {
    // Constant arithmetic right-shift in Yao is wire re-indexing + sign-bit
    // fanout: zero non-free AND gates, zero bandwidth, zero rounds.
    return {0.0, 0.0, 0.0};
  }

  return {0.0, 0.0, 0.0};
}

LogicalResult MPCPartitionAnalysis::solve() {
  partitions.clear();
  analyzedFunctions.clear();
  allValueSchemes.clear();
  allValueConversions.clear();
  allOpAssignments.clear();

  SymbolTableCollection symbolTable;
  if (auto funcOp = dyn_cast<func::FuncOp>(rootOp)) {
    return analyzeFunction(funcOp, symbolTable);
  }

  WalkResult result = rootOp->walk([&](func::FuncOp funcOp) {
    if (failed(analyzeFunction(funcOp, symbolTable))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted() ? failure() : success();
}

LogicalResult MPCPartitionAnalysis::analyzeFunction(
    func::FuncOp funcOp, SymbolTableCollection& symbolTable) {
  if (funcOp.isDeclaration()) return success();

  DataFlowSolver dataFlowSolver;
  dataflow::loadBaselineAnalyses(dataFlowSolver);
  dataFlowSolver.load<SecretnessAnalysis>();
  if (failed(dataFlowSolver.initializeAndRun(funcOp))) {
    return funcOp.emitOpError("failed to run secretness analysis");
  }

  if (!functionTouchesSecretsOrMPC(funcOp, dataFlowSolver)) {
    return success();
  }

  if (!funcOp.getBody().hasOneBlock()) {
    return funcOp.emitOpError(
        "MPC partitioning currently supports only single-block functions");
  }

  PartitionProblem problem;
  problem.numSchemes = kNumSchemes;
  problem.schemeNames = {"secret_sharing", "garbled_circuit"};
  problem.latencyWeight = options.latencyWeight;
  problem.bandwidthWeight = options.bandwidthWeight;
  if (options.enableActivationCosts) {
    problem.activations = {
        {"arith_mt",
         {options.arithActivationBandwidth, 0.0,
          options.arithActivationLatency}},
        {"yao",
         {options.yaoActivationBandwidth, 0.0, options.yaoActivationLatency}},
        {"a2y", {0.0, 0.0, options.a2yActivationLatency}},
        {"y2a",
         {options.y2aActivationBandwidth, 0.0, options.y2aActivationLatency}},
    };
  }

  DenseMap<Operation*, LoopCarriedSets> loopCarriedCache;

  FunctionPartition partition;
  partition.funcOp = funcOp;

  DenseMap<Value, ValueId> valueToId;
  SmallVector<Value> idToValue;

  struct CandidateChoice {
    KernelOp kernel = nullptr;
    std::optional<Scheme> scheme;
  };

  struct BuiltOpMeta {
    Operation* op = nullptr;
    SmallVector<CandidateChoice, 2> choices;
    // Maps each op operand index -> index in OpSpec::operands, or -1 if
    // untracked (public).
    SmallVector<int> operandToTrackedIdx;
    // True for untracked public operands that should be promoted via
    // `mpc.assign_scheme` when this op uses a built-in scheme (false for
    // index/shape operands, constant shift amounts, and unused DPS inits).
    SmallVector<bool> promotePublicOperands;
    // Maps each op result index -> index in OpSpec::results, or -1 if
    // untracked (public).
    SmallVector<int> resultToTrackedIdx;
    // Implicitly captured tracked secret values used inside a region-bearing
    // op (`linalg::LinalgOp` or `tensor::PadOp`), along with their index in
    // `OpSpec::operands`.
    SmallVector<std::pair<Value, int>> capturedTrackedOperands;
  };
  std::vector<BuiltOpMeta> builtOps;

  // Index module-level `mpc.kernel ... for "<op>"` declarations so unpinned
  // ops can automatically discover competing kernel implementations.
  llvm::StringMap<SmallVector<KernelOp>> targetOpKernels;
  if (auto moduleOp = funcOp->getParentOfType<ModuleOp>()) {
    for (KernelOp kernel : moduleOp.getOps<KernelOp>()) {
      if (std::optional<StringRef> targetOp = kernel.getTargetOp()) {
        targetOpKernels[*targetOp].push_back(kernel);
      }
    }
  }

  auto getCanonical = [&](Value v) -> Value {
    return partition.getCanonicalValue(v);
  };

  auto addProblemValue = [&](Value val, CleartextIntInfo info,
                             std::optional<Scheme> pinnedInputScheme,
                             double bwWeight, double latWeight,
                             std::string name) -> ValueId {
    ValueId id = static_cast<ValueId>(problem.values.size());
    ValueSpec spec;
    spec.name = std::move(name);
    if (pinnedInputScheme.has_value()) {
      spec.allowedInputSchemes = {static_cast<SchemeId>(*pinnedInputScheme)};
    }
    const double elemBwWeight =
        bwWeight * static_cast<double>(info.numElements);
    spec.conversions = {
        {static_cast<SchemeId>(Scheme::kSecretSharing),
         static_cast<SchemeId>(Scheme::kGarbledCircuit),
         scaleCost(
             getConversionCost(Scheme::kSecretSharing, Scheme::kGarbledCircuit,
                               info.bitWidth, options),
             elemBwWeight, latWeight),
         getConversionActivationIds(Scheme::kSecretSharing,
                                    Scheme::kGarbledCircuit, options)},
        {static_cast<SchemeId>(Scheme::kGarbledCircuit),
         static_cast<SchemeId>(Scheme::kSecretSharing),
         scaleCost(
             getConversionCost(Scheme::kGarbledCircuit, Scheme::kSecretSharing,
                               info.bitWidth, options),
             elemBwWeight, latWeight),
         getConversionActivationIds(Scheme::kGarbledCircuit,
                                    Scheme::kSecretSharing, options)},
    };
    problem.values.push_back(std::move(spec));
    valueToId[val] = id;
    idToValue.push_back(val);
    return id;
  };

  // Compute transitive secretness starting from `secret.secret` (via
  // SecretnessAnalysis), `mpc.party`, `mpc.scheme`, concrete MPC types, and
  // MPC value-producing ops, propagating through ops, `secret.generic`,
  // `linalg::LinalgOp`, `tensor::PadOp`, and `RegionBranchOpInterface`
  // forwarding edges to a fixed point.
  DenseSet<Value> mpcSecretValues;
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    if (isSecret(arg, &dataFlowSolver) || isMPCType(arg.getType()) ||
        isa<secret::SecretType>(arg.getType()) ||
        funcOp.getArgAttr(idx, MPCDialect::kSchemeAttrName) ||
        funcOp.getArgAttr(idx, MPCDialect::kPartyAttrName)) {
      mpcSecretValues.insert(arg);
    }
  }
  funcOp.walk([&](Operation* op) {
    for (Value res : op->getResults()) {
      if (isSecret(res, &dataFlowSolver) || isMPCType(res.getType()) ||
          isa<secret::SecretType>(res.getType()) ||
          isa<AssignSchemeOp, InputOp, FromPublicOp, ConvertSchemeOp,
              ConvertOp>(op)) {
        mpcSecretValues.insert(res);
      }
    }
  });
  bool secretChanged = true;
  while (secretChanged) {
    secretChanged = false;
    funcOp.walk([&](Operation* op) {
      if (isa<RevealOp, func::ReturnOp, secret::YieldOp, linalg::YieldOp,
              tensor::YieldOp>(op) ||
          isRegionBranchTerminatorOfParent(*op)) {
        return;
      }
      if (auto genericOp = dyn_cast<secret::GenericOp>(op)) {
        Block* body = genericOp.getBody();
        for (auto [idx, arg] : llvm::enumerate(body->getArguments())) {
          if (mpcSecretValues.contains(genericOp.getOperand(idx))) {
            secretChanged |= mpcSecretValues.insert(arg).second;
          }
        }
        if (auto yieldOp = dyn_cast<secret::YieldOp>(body->getTerminator())) {
          for (auto [idx, yieldVal] : llvm::enumerate(yieldOp.getOperands())) {
            if (mpcSecretValues.contains(yieldVal)) {
              secretChanged |=
                  mpcSecretValues.insert(genericOp.getResult(idx)).second;
            }
          }
        }
        return;
      }
      if (auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op)) {
        RegionBranchSuccessorMapping operandToInputs;
        regionBranchOp.getSuccessorOperandInputMapping(operandToInputs);
        // Any secret forwarding operand marks all targets in its successor
        // equivalence class secret, so backedges (e.g. `scf.for` initialized
        // with public 0) propagate secretness to the iter_arg and result.
        llvm::EquivalenceClasses<Value> eqClasses;
        for (auto& [operand, inputs] : operandToInputs) {
          if (inputs.empty()) continue;
          for (Value target : inputs) {
            eqClasses.unionSets(inputs.front(), target);
          }
        }
        DenseSet<Value> secretLeaders;
        for (auto& [operand, inputs] : operandToInputs) {
          if (inputs.empty()) continue;
          if (mpcSecretValues.contains(operand->get())) {
            secretLeaders.insert(eqClasses.getLeaderValue(inputs.front()));
          }
          for (Value target : inputs) {
            if (mpcSecretValues.contains(target)) {
              secretLeaders.insert(eqClasses.getLeaderValue(target));
            }
          }
        }
        for (auto& [operand, inputs] : operandToInputs) {
          for (Value target : inputs) {
            if (secretLeaders.contains(eqClasses.getLeaderValue(target))) {
              secretChanged |= mpcSecretValues.insert(target).second;
            }
          }
        }
        return;
      }
      // Skip operations nested inside linalg/pad regions; their enclosing op
      // handles secret propagation to its results below.
      if (op->getParentOfType<linalg::LinalgOp>() ||
          op->getParentOfType<tensor::PadOp>()) {
        return;
      }
      bool anyOperandSecret = llvm::any_of(op->getOperands(), [&](Value v) {
        return mpcSecretValues.contains(v);
      });
      if (!anyOperandSecret &&
          (isa<linalg::LinalgOp>(op) || isa<tensor::PadOp>(op))) {
        visitUsedValuesDefinedAbove(op->getRegion(0), [&](OpOperand* use) {
          if (mpcSecretValues.contains(use->get())) anyOperandSecret = true;
        });
      }
      if (!anyOperandSecret) return;
      for (Value res : op->getResults()) {
        secretChanged |= mpcSecretValues.insert(res).second;
      }
    });
  }

  auto isValueSecret = [&](Value v) { return mpcSecretValues.contains(v); };

  // 1. Register secret / MPC function arguments.
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    auto schemeAttr =
        funcOp.getArgAttrOfType<SchemeAttr>(idx, MPCDialect::kSchemeAttrName);
    auto partyAttr =
        funcOp.getArgAttrOfType<PartyAttr>(idx, MPCDialect::kPartyAttrName);
    if (!isValueSecret(arg) && !schemeAttr && !partyAttr) continue;

    if (partyAttr && isMPCType(arg.getType())) {
      return funcOp.emitOpError()
             << "argument #" << idx << " already has MPC type " << arg.getType()
             << " and cannot also carry 'mpc.party'";
    }

    std::optional<Scheme> pinnedInputScheme = getSchemeForType(arg.getType());
    if (schemeAttr) {
      std::optional<Scheme> attrScheme = parseSchemeAttr(schemeAttr);
      if (!attrScheme) {
        return funcOp.emitOpError()
               << "argument #" << idx << " has unknown mpc.scheme '"
               << schemeAttr.getScheme() << "'";
      }
      if (pinnedInputScheme && *pinnedInputScheme != *attrScheme) {
        return funcOp.emitOpError()
               << "argument #" << idx << " has type " << arg.getType()
               << " (scheme '" << schemeName(*pinnedInputScheme)
               << "'), which conflicts with mpc.scheme '"
               << schemeAttr.getScheme() << "'";
      }
      pinnedInputScheme = *attrScheme;
    }

    auto intInfo = getCleartextIntInfo(arg.getType());
    if (!intInfo) {
      return funcOp.emitOpError()
             << "secret argument #" << idx << " has type " << arg.getType()
             << ", but MPC partitioning currently supports only signless "
                "integer scalars and statically shaped ranked tensors thereof";
    }
    addProblemValue(arg, *intInfo, pinnedInputScheme,
                    /*bwWeight=*/1.0, /*latWeight=*/1.0,
                    "arg" + std::to_string(idx));
  }

  // 2. Walk operations in program order, handling single-block secret.generic
  // regions transparently and RegionBranchOpInterface ops recursively.
  std::function<LogicalResult(Block&, bool)> visitBlock =
      [&](Block& block, bool insideGeneric) -> LogicalResult {
    const double blockWeight =
        getExecutionWeight(block.getParent(), options.unknownLoopIterations);

    for (Operation& op : block) {
      if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
        for (auto [resIdx, retVal] : llvm::enumerate(returnOp.getOperands())) {
          Value canon = getCanonical(retVal);
          auto it = valueToId.find(canon);
          std::optional<Scheme> reqScheme =
              getSchemeForType(funcOp.getResultTypes()[resIdx]);
          if (auto schemeAttr = funcOp.getResultAttrOfType<SchemeAttr>(
                  resIdx, MPCDialect::kSchemeAttrName)) {
            std::optional<Scheme> attrScheme = parseSchemeAttr(schemeAttr);
            if (!attrScheme) {
              return funcOp.emitOpError()
                     << "result #" << resIdx << " has unknown mpc.scheme '"
                     << schemeAttr.getScheme() << "'";
            }
            if (reqScheme && *reqScheme != *attrScheme) {
              return funcOp.emitOpError()
                     << "result #" << resIdx << " has type "
                     << funcOp.getResultTypes()[resIdx] << " (scheme '"
                     << schemeName(*reqScheme)
                     << "'), which conflicts with mpc.scheme '"
                     << schemeAttr.getScheme() << "'";
            }
            reqScheme = *attrScheme;
          }
          if (it == valueToId.end()) {
            if (reqScheme.has_value()) {
              return returnOp.emitOpError()
                     << "return value #" << resIdx
                     << " is not secret, but function result #" << resIdx
                     << " requires scheme '" << schemeName(*reqScheme) << "'";
            }
            continue;
          }
          if (reqScheme.has_value()) {
            problem.values[it->second].requiredOutputScheme =
                static_cast<SchemeId>(*reqScheme);
          }
        }
        continue;
      }

      if (isa<secret::YieldOp>(op)) {
        continue;
      }

      if (isRegionBranchTerminatorOfParent(op)) {
        // Handled by the enclosing RegionBranchOpInterface case.
        continue;
      }

      if (auto genericOp = dyn_cast<secret::GenericOp>(op)) {
        if (insideGeneric) {
          return genericOp.emitOpError(
              "nested secret.generic is not supported in MPC partitioning");
        }
        if (!genericOp.getRegion().hasOneBlock()) {
          return genericOp.emitOpError(
              "multi-block secret.generic is not supported in MPC "
              "partitioning");
        }
        Block* genericBody = genericOp.getBody();
        for (auto [argIdx, bodyArg] :
             llvm::enumerate(genericBody->getArguments())) {
          Value outer = getCanonical(genericOp.getOperand(argIdx));
          partition.canonicalValues[bodyArg] = outer;
        }
        if (failed(visitBlock(*genericBody, /*insideGeneric=*/true))) {
          return failure();
        }
        auto yieldOp = cast<secret::YieldOp>(genericBody->getTerminator());
        for (auto [resIdx, yieldVal] : llvm::enumerate(yieldOp.getOperands())) {
          partition.canonicalValues[genericOp.getResult(resIdx)] =
              getCanonical(yieldVal);
        }
        continue;
      }

      if (auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op)) {
        for (Region& region : op.getRegions()) {
          if (!region.empty() && !region.hasOneBlock()) {
            return op.emitOpError(
                "multi-block regions inside RegionBranchOpInterface are not "
                "supported in MPC partitioning");
          }
        }

        RegionBranchSuccessorMapping operandToInputs;
        regionBranchOp.getSuccessorOperandInputMapping(operandToInputs);

        DenseSet<OpOperand*> forwardedOperands;
        DenseSet<Value> allTargetSet;
        llvm::EquivalenceClasses<Value> eqClasses;
        for (auto& [operand, inputs] : operandToInputs) {
          forwardedOperands.insert(operand);
          for (Value target : inputs) {
            allTargetSet.insert(target);
            eqClasses.unionSets(inputs.front(), target);
          }
        }

        // Check that non-forwarding control-flow operands (e.g. scf.if
        // condition, scf.for bounds/step) are public.
        for (OpOperand& opd : op.getOpOperands()) {
          if (forwardedOperands.contains(&opd)) continue;
          if (isValueSecret(opd.get()) ||
              valueToId.contains(getCanonical(opd.get()))) {
            return op.emitOpError()
                   << "secret control-flow operand #" << opd.getOperandNumber()
                   << " is not supported in MPC partitioning (secret-dependent "
                      "control flow leaks secrets; convert to arith.select "
                      "first)";
          }
        }

        // Collect successor inputs in deterministic IR order: region block
        // arguments first, then op results. Also check non-successor inputs
        // (such as loop induction variables) are not secret.
        SmallVector<Value> orderedTargets;
        for (Region& region : op.getRegions()) {
          if (region.empty()) continue;
          for (BlockArgument arg : region.front().getArguments()) {
            if (allTargetSet.contains(arg)) {
              orderedTargets.push_back(arg);
            } else if (isValueSecret(arg)) {
              return op.emitOpError()
                     << "secret non-forwarded block argument #"
                     << arg.getArgNumber()
                     << " is not supported in MPC partitioning";
            }
          }
        }
        for (OpResult res : op.getResults()) {
          if (allTargetSet.contains(res)) {
            orderedTargets.push_back(res);
          } else if (isValueSecret(res)) {
            return op.emitOpError()
                   << "secret non-forwarded result #" << res.getResultNumber()
                   << " is not supported in MPC partitioning";
          }
        }

        // Group successor inputs by equivalence class in deterministic order.
        DenseMap<Value, SmallVector<Value>> leaderToMembers;
        SmallVector<Value> orderedLeaders;
        for (Value target : orderedTargets) {
          Value leader = eqClasses.getLeaderValue(target);
          auto [it, inserted] = leaderToMembers.try_emplace(leader);
          if (inserted) orderedLeaders.push_back(leader);
          it->second.push_back(target);
        }

        // Register secret equivalence classes as linkedValueGroups BEFORE
        // descending into the regions so inner ops see secret block arguments.
        for (Value leader : orderedLeaders) {
          const SmallVector<Value>& members = leaderToMembers[leader];
          bool groupIsSecret = llvm::any_of(members, isValueSecret);
          if (!groupIsSecret) {
            // Also check whether any entry operand feeding this group is
            // already tracked (e.g. produced by an earlier pinned kernel).
            for (OpOperand& opd : op.getOpOperands()) {
              auto it = operandToInputs.find(&opd);
              if (it == operandToInputs.end()) continue;
              if (eqClasses.getLeaderValue(it->second.front()) == leader &&
                  valueToId.contains(getCanonical(opd.get()))) {
                groupIsSecret = true;
                break;
              }
            }
          }
          if (!groupIsSecret) continue;

          std::vector<ValueId> groupIds;
          groupIds.reserve(members.size());
          for (Value target : members) {
            auto intInfo = getCleartextIntInfo(target.getType());
            if (!intInfo) {
              return op.emitOpError()
                     << "secret successor input has type " << target.getType()
                     << ", but MPC partitioning currently supports only "
                        "signless integer scalars and statically shaped ranked "
                        "tensors thereof";
            }
            double targetBwWeight = blockWeight;
            double targetLatWeight = getValueLatencyWeight(
                target, block.getParent(), options.unknownLoopIterations,
                loopCarriedCache);
            std::string targetName = op.getName().getStringRef().str();
            if (auto blockArg = dyn_cast<BlockArgument>(target)) {
              Region* argRegion = blockArg.getOwner()->getParent();
              targetBwWeight =
                  getExecutionWeight(argRegion, options.unknownLoopIterations);
              targetLatWeight = getValueLatencyWeight(
                  target, argRegion, options.unknownLoopIterations,
                  loopCarriedCache);
              targetName += "_barg" + std::to_string(blockArg.getArgNumber());
            } else {
              auto opRes = cast<OpResult>(target);
              targetName += "_res" + std::to_string(opRes.getResultNumber());
            }
            ValueId id = addProblemValue(
                target, *intInfo, getSchemeForType(target.getType()),
                targetBwWeight, targetLatWeight, std::move(targetName));
            groupIds.push_back(id);
          }
          problem.linkedValueGroups.push_back(std::move(groupIds));
        }

        // Recursively visit each non-empty region.
        for (Region& region : op.getRegions()) {
          if (region.empty()) continue;
          if (failed(visitBlock(region.front(), insideGeneric))) {
            return failure();
          }
          Operation* terminator = region.front().getTerminator();
          if (isa<RegionBranchTerminatorOpInterface>(terminator)) {
            for (OpOperand& opd : terminator->getOpOperands()) {
              if (forwardedOperands.contains(&opd)) continue;
              if (isValueSecret(opd.get()) ||
                  valueToId.contains(getCanonical(opd.get()))) {
                return terminator->emitOpError()
                       << "secret control-flow operand #"
                       << opd.getOperandNumber()
                       << " is not supported in MPC partitioning "
                          "(secret-dependent control flow leaks secrets)";
              }
            }
          }
        }

        // Emit forwarding edges in deterministic IR order: parent op operands
        // first, then each region terminator's operands.
        auto processForwardingOperand = [&](OpOperand& opd) -> LogicalResult {
          auto it = operandToInputs.find(&opd);
          if (it == operandToInputs.end()) return success();
          const SmallVector<Value>& targets = it->second;
          if (targets.empty()) return success();

          Value srcCanon = getCanonical(opd.get());
          bool srcTracked = valueToId.contains(srcCanon);
          bool dstTracked = valueToId.contains(targets.front());
          if (srcTracked && !dstTracked) {
            return opd.getOwner()->emitOpError()
                   << "secret forwarding operand #" << opd.getOperandNumber()
                   << " feeds a non-secret RegionBranchOpInterface boundary";
          }
          if (!srcTracked && dstTracked) {
            // Public value promoted into whatever scheme the secret successor
            // group selects (via `mpc.assign_scheme`), at zero conversion cost.
            if (!getCleartextIntInfo(opd.get().getType())) {
              return opd.getOwner()->emitOpError()
                     << "public forwarding operand #" << opd.getOperandNumber()
                     << " has type " << opd.get().getType()
                     << ", which cannot be promoted into an MPC scheme";
            }
            return success();
          }
          if (!srcTracked) return success();

          ValueId srcId = valueToId[srcCanon];
          for (Value target : targets) {
            ValueId targetId = valueToId.at(target);
            bool isAcyclic = isAcyclicForwardEdge(regionBranchOp, &opd, target);
            problem.forwardEdges.push_back({srcId, targetId, isAcyclic});
          }
          return success();
        };

        for (OpOperand& opd : op.getOpOperands()) {
          if (failed(processForwardingOperand(opd))) return failure();
        }
        for (Region& region : op.getRegions()) {
          if (region.empty()) continue;
          Operation* terminator = region.front().getTerminator();
          if (!isa<RegionBranchTerminatorOpInterface>(terminator)) continue;
          for (OpOperand& opd : terminator->getOpOperands()) {
            if (failed(processForwardingOperand(opd))) return failure();
          }
        }

        continue;
      }

      auto kernelAttr =
          op.getAttrOfType<KernelAttr>(MPCDialect::kKernelAttrName);
      auto kernelCandidatesAttr = op.getAttrOfType<KernelCandidatesAttr>(
          MPCDialect::kKernelCandidatesAttrName);
      auto schemeAttr =
          op.getAttrOfType<SchemeAttr>(MPCDialect::kSchemeAttrName);
      auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
      auto padOp = dyn_cast<tensor::PadOp>(op);
      bool anyTrackedOperand = llvm::any_of(op.getOperands(), [&](Value v) {
        return valueToId.contains(getCanonical(v));
      });
      bool anyTrackedCaptured = false;
      if (linalgOp || padOp) {
        visitUsedValuesDefinedAbove(op.getRegion(0), [&](OpOperand* use) {
          if (valueToId.contains(getCanonical(use->get()))) {
            anyTrackedCaptured = true;
          }
        });
      }
      bool anyMPCType = llvm::any_of(op.getOperandTypes(), isMPCType) ||
                        llvm::any_of(op.getResultTypes(), isMPCType);

      // Skip purely public operations with no MPC annotations or types.
      if (!kernelAttr && !kernelCandidatesAttr && !schemeAttr &&
          !isa<ConvertSchemeOp, AssignSchemeOp, InputOp, FromPublicOp,
               RevealOp>(op) &&
          !anyTrackedOperand && !anyTrackedCaptured && !anyMPCType) {
        continue;
      }

      if (op.getNumRegions() > 0 && !linalgOp && !padOp) {
        return op.emitOpError()
               << "region-bearing operation is not supported in MPC "
                  "partitioning";
      }

      OpSpec opSpec;
      opSpec.name = op.getName().getStringRef().str();
      BuiltOpMeta meta;
      meta.op = &op;
      meta.operandToTrackedIdx.assign(op.getNumOperands(), -1);
      meta.promotePublicOperands.assign(op.getNumOperands(), false);
      meta.resultToTrackedIdx.assign(op.getNumResults(), -1);

      bool allOperandsTracked = true;
      for (auto [m, operand] : llvm::enumerate(op.getOperands())) {
        Value canon = getCanonical(operand);
        auto valIt = valueToId.find(canon);
        if (valIt != valueToId.end()) {
          // Reject secret indices / shape descriptors on structural tensor ops.
          if (isStructuralTensorOp(&op) && !isTensorDataOperand(&op, m)) {
            return op.emitOpError()
                   << "secret index/shape operand #" << m
                   << " is not supported in MPC partitioning (secret-dependent "
                      "indexing leaks secrets)";
          }
          // Skip dead secret operands on linalg ops only if unused; otherwise
          // track them.
          if (linalgOp &&
              !linalgOp.payloadUsesValueFromOperand(&op.getOpOperand(m))) {
            continue;
          }
          meta.operandToTrackedIdx[m] =
              static_cast<int>(opSpec.operands.size());
          opSpec.operands.push_back(valIt->second);
        } else {
          allOperandsTracked = false;
        }
      }

      // Collect tracked secret values implicitly captured by `linalg` or
      // `tensor.pad` regions (deduplicated in deterministic order).
      if (linalgOp || padOp) {
        DenseSet<Value> seenCaptured;
        visitUsedValuesDefinedAbove(op.getRegion(0), [&](OpOperand* use) {
          Value canon = getCanonical(use->get());
          auto valIt = valueToId.find(canon);
          if (valIt == valueToId.end()) return;
          if (!seenCaptured.insert(canon).second) return;
          int trackedIdx = static_cast<int>(opSpec.operands.size());
          opSpec.operands.push_back(valIt->second);
          meta.capturedTrackedOperands.push_back({canon, trackedIdx});
        });
      }

      // Mark which public operands should be promoted via `mpc.assign_scheme`
      // when using a built-in scheme.
      bool publicOperandsValidForBuiltin = true;
      if (linalgOp) {
        for (size_t m = 0; m < op.getNumOperands(); ++m) {
          if (meta.operandToTrackedIdx[m] >= 0) continue;
          if (!linalgOp.payloadUsesValueFromOperand(&op.getOpOperand(m))) {
            // Unused DPS init (e.g. `tensor.empty()`) or unused window tensor.
            continue;
          }
          if (!getCleartextIntInfo(op.getOperand(m).getType())) {
            publicOperandsValidForBuiltin = false;
            break;
          }
          meta.promotePublicOperands[m] = true;
        }
      } else if (isStructuralTensorOp(&op)) {
        for (size_t m = 0; m < op.getNumOperands(); ++m) {
          if (meta.operandToTrackedIdx[m] >= 0) continue;
          if (!isTensorDataOperand(&op, m)) continue;
          if (!getCleartextIntInfo(op.getOperand(m).getType())) {
            publicOperandsValidForBuiltin = false;
            break;
          }
          meta.promotePublicOperands[m] = true;
        }
      } else if (isBuiltinArithOp(op)) {
        for (size_t m = 0; m < op.getNumOperands(); ++m) {
          if (meta.operandToTrackedIdx[m] >= 0) continue;
          if (isa<arith::ShRSIOp>(op) && m == 1) {
            // Constant shift amount stays a public constant, never promoted.
            continue;
          }
          if (!getCleartextIntInfo(op.getOperand(m).getType())) {
            publicOperandsValidForBuiltin = false;
            break;
          }
          meta.promotePublicOperands[m] = true;
        }
      } else {
        for (size_t m = 0; m < op.getNumOperands(); ++m) {
          if (meta.operandToTrackedIdx[m] >= 0) continue;
          if (!getCleartextIntInfo(op.getOperand(m).getType())) {
            publicOperandsValidForBuiltin = false;
            break;
          }
        }
      }

      // Validate `tensor.pad` region structure (single block yielding a single
      // signless int scalar pad value, optionally via a local arith.constant).
      if (padOp) {
        if (!padOp.getRegion().hasOneBlock()) {
          return padOp.emitOpError(
              "multi-block tensor.pad is not supported in MPC partitioning");
        }
        Block& padBlock = padOp.getRegion().front();
        auto padYield = dyn_cast<tensor::YieldOp>(padBlock.getTerminator());
        if (!padYield) {
          return padOp.emitOpError("expected tensor.yield terminator");
        }
        for (Operation& innerOp : padBlock.without_terminator()) {
          if (!isa<arith::ConstantOp, AssignSchemeOp, FromPublicOp>(innerOp)) {
            return padOp.emitOpError(
                "only constant or captured pad values are supported in MPC "
                "partitioning");
          }
        }
        if (!getCleartextIntInfo(padYield.getValue().getType())) {
          return padOp.emitOpError() << "pad value has unsupported type "
                                     << padYield.getValue().getType();
        }
      }

      const double opLatWeight = getOpLatencyWeight(
          &op, options.unknownLoopIterations, loopCarriedCache);

      bool resultsInitialized = false;
      auto ensureTrackedResults =
          [&](ArrayRef<std::optional<Scheme>> resSchemes,
              ArrayRef<Type> resTypes, bool strictErrors,
              StringRef sourceDesc) -> FailureOr<bool> {
        if (!resultsInitialized) {
          for (auto [r, resScheme] : llvm::enumerate(resSchemes)) {
            if (!resScheme.has_value()) continue;
            auto intInfo = getCleartextIntInfo(resTypes[r]);
            if (!intInfo) {
              if (!strictErrors) return false;
              return op.emitOpError()
                     << "result #" << r << " (" << sourceDesc
                     << ") has unsupported type " << resTypes[r]
                     << " (MPC partitioning supports signless integer scalars "
                        "and statically shaped ranked tensors thereof)";
            }
            double resLatWeight = getValueLatencyWeight(
                op.getResult(r), block.getParent(),
                options.unknownLoopIterations, loopCarriedCache);
            ValueId resId = addProblemValue(
                op.getResult(r), *intInfo, std::nullopt, blockWeight,
                resLatWeight, opSpec.name + "_r" + std::to_string(r));
            meta.resultToTrackedIdx[r] =
                static_cast<int>(opSpec.results.size());
            opSpec.results.push_back(resId);
          }
          resultsInitialized = true;
          return true;
        }
        for (auto [r, resScheme] : llvm::enumerate(resSchemes)) {
          bool expectedTracked = meta.resultToTrackedIdx[r] >= 0;
          if (resScheme.has_value() != expectedTracked) {
            if (!strictErrors) return false;
            return op.emitOpError()
                   << "candidate " << sourceDesc
                   << " disagrees with other candidates on whether result #"
                   << r << " is secret";
          }
        }
        return true;
      };

      auto tryAddKernelCandidate = [&](KernelOp kernel,
                                       bool strictErrors) -> FailureOr<bool> {
        if (!meta.capturedTrackedOperands.empty()) {
          if (!strictErrors) return false;
          return op.emitOpError()
                 << "cannot bind op with implicitly captured secret values to "
                    "kernel '@"
                 << kernel.getSymName() << "'";
        }
        FunctionType kernelTy = kernel.getFunctionType();
        if (kernelTy.getNumInputs() != op.getNumOperands() ||
            kernelTy.getNumResults() != op.getNumResults()) {
          if (!strictErrors) return false;
          return op.emitOpError() << "kernel '@" << kernel.getSymName()
                                  << "' arity does not match operation";
        }

        for (auto [m, operandTy, argTy] :
             llvm::enumerate(op.getOperandTypes(), kernelTy.getInputs())) {
          if (!isRepresentationOf(argTy, unwrapCleartextType(operandTy)) &&
              !isRepresentationOf(argTy, operandTy)) {
            if (!strictErrors) return false;
            return op.emitOpError()
                   << "operand #" << m << " of type " << operandTy
                   << " does not match kernel '@" << kernel.getSymName()
                   << "' argument type " << argTy;
          }
        }
        for (auto [r, resTy, kResTy] :
             llvm::enumerate(op.getResultTypes(), kernelTy.getResults())) {
          if (!isRepresentationOf(kResTy, unwrapCleartextType(resTy)) &&
              !isRepresentationOf(kResTy, resTy)) {
            if (!strictErrors) return false;
            return op.emitOpError()
                   << "result #" << r << " of type " << resTy
                   << " does not match kernel '@" << kernel.getSymName()
                   << "' result type " << kResTy;
          }
        }

        CandidateSpec cand;
        cand.name = kernel.getSymName().str();
        for (size_t m = 0; m < op.getNumOperands(); ++m) {
          Type argTy = kernelTy.getInput(m);
          std::optional<Scheme> argScheme = getSchemeForType(argTy);
          bool isTracked = meta.operandToTrackedIdx[m] >= 0;
          if (isTracked) {
            if (!argScheme.has_value()) {
              if (!strictErrors) return false;
              return op.emitOpError()
                     << "operand #" << m << " is secret, but pinned kernel '@"
                     << kernel.getSymName() << "' expects non-MPC type "
                     << argTy << " (implicit reveal is not supported)";
            }
            cand.operandSchemes.push_back(static_cast<SchemeId>(*argScheme));
          } else if (argScheme.has_value()) {
            if (!strictErrors) return false;
            return op.emitOpError()
                   << "operand #" << m << " is not secret, but pinned kernel '@"
                   << kernel.getSymName() << "' expects MPC type " << argTy;
          }
        }

        SmallVector<std::optional<Scheme>> resSchemes;
        resSchemes.reserve(op.getNumResults());
        for (size_t r = 0; r < op.getNumResults(); ++r) {
          resSchemes.push_back(getSchemeForType(kernelTy.getResult(r)));
        }
        FailureOr<bool> ok =
            ensureTrackedResults(resSchemes, kernelTy.getResults(),
                                 strictErrors, kernel.getSymName());
        if (failed(ok)) return failure();
        if (!*ok) return false;

        for (size_t r = 0; r < op.getNumResults(); ++r) {
          if (resSchemes[r].has_value()) {
            cand.resultSchemes.push_back(static_cast<SchemeId>(*resSchemes[r]));
          }
        }
        KernelCostInfo kInfo = estimateKernelCost(kernel, options);
        cand.cost = scaleCost(kInfo.cost, blockWeight, opLatWeight);
        cand.activationIds = std::move(kInfo.activationIds);
        opSpec.candidates.push_back(std::move(cand));
        meta.choices.push_back({kernel, std::nullopt});
        return true;
      };

      unsigned bitWidth = getOpBitWidth(&op);
      double opNumElems = static_cast<double>(getOpNumElements(&op));
      bool hasPublicOperand =
          !allOperandsTracked ||
          llvm::any_of(op.getOperands(), isPublicOriginated);

      auto addUniformCandidate = [&](Scheme scheme, Cost baseCost,
                                     std::vector<int> acts) -> LogicalResult {
        SmallVector<std::optional<Scheme>> resSchemes(op.getNumResults(),
                                                      scheme);
        SmallVector<Type> resTypes(op.getResultTypes().begin(),
                                   op.getResultTypes().end());
        FailureOr<bool> ok = ensureTrackedResults(
            resSchemes, resTypes, /*strictErrors=*/true, schemeName(scheme));
        if (failed(ok)) return failure();

        CandidateSpec cand;
        cand.name = schemeName(scheme).str();
        cand.operandSchemes.assign(opSpec.operands.size(),
                                   static_cast<SchemeId>(scheme));
        cand.resultSchemes.assign(opSpec.results.size(),
                                  static_cast<SchemeId>(scheme));
        cand.cost = scaleCost(baseCost, blockWeight, opLatWeight);
        cand.activationIds = std::move(acts);
        opSpec.candidates.push_back(std::move(cand));
        meta.choices.push_back({nullptr, scheme});
        return success();
      };

      auto addUniformBuiltinCandidate = [&](Scheme scheme) -> LogicalResult {
        if (linalgOp) {
          auto lInfo =
              estimateLinalgOpCost(linalgOp, scheme, mpcSecretValues, options);
          if (!lInfo) {
            return op.emitOpError()
                   << "cannot estimate cost for linalg op in scheme '"
                   << schemeName(scheme) << "'";
          }
          return addUniformCandidate(scheme, lInfo->cost,
                                     std::move(lInfo->activationIds));
        }
        if (isStructuralTensorOp(&op)) {
          return addUniformCandidate(scheme, Cost{0.0, 0.0, 0.0}, {});
        }
        Cost elemCost =
            getBuiltinOpCost(&op, scheme, bitWidth, options, hasPublicOperand);
        Cost scaledElem = scaleCost(elemCost, opNumElems, 1.0);
        return addUniformCandidate(
            scheme, scaledElem,
            getBuiltinActivationIds(&op, scheme, hasPublicOperand, options));
      };

      auto opSupportsBuiltInScheme = [&](Scheme scheme) -> bool {
        if (linalgOp) {
          return estimateLinalgOpCost(linalgOp, scheme, mpcSecretValues,
                                      options)
              .has_value();
        }
        if (isStructuralTensorOp(&op)) {
          return true;
        }
        return builtinSupportsScheme(op, scheme);
      };

      if (auto convSchemeOp = dyn_cast<ConvertSchemeOp>(op)) {
        if (kernelAttr || kernelCandidatesAttr || schemeAttr) {
          return op.emitOpError(
              "mpc.convert_scheme cannot carry mpc.scheme, mpc.kernel, or "
              "mpc.kernel_candidates attributes");
        }
        if (!allOperandsTracked) {
          return op.emitOpError("mpc.convert_scheme operand is not secret");
        }
        std::optional<Scheme> src = parseSchemeAttr(convSchemeOp.getFrom());
        std::optional<Scheme> dst = parseSchemeAttr(convSchemeOp.getTo());
        if (!src) {
          return op.emitOpError() << "unknown source mpc.scheme '"
                                  << convSchemeOp.getFrom().getScheme() << "'";
        }
        if (!dst) {
          return op.emitOpError() << "unknown destination mpc.scheme '"
                                  << convSchemeOp.getTo().getScheme() << "'";
        }
        SmallVector<std::optional<Scheme>> resSchemes = {*dst};
        SmallVector<Type> resTypes = {convSchemeOp.getOutput().getType()};
        if (failed(ensureTrackedResults(resSchemes, resTypes,
                                        /*strictErrors=*/true,
                                        "convert_scheme"))) {
          return failure();
        }
        CandidateSpec cand;
        cand.name = "convert_scheme";
        cand.operandSchemes = {static_cast<SchemeId>(*src)};
        cand.resultSchemes = {static_cast<SchemeId>(*dst)};
        cand.cost = scaleCost(getConversionCost(*src, *dst, bitWidth, options),
                              blockWeight * opNumElems, opLatWeight);
        cand.activationIds = getConversionActivationIds(*src, *dst, options);
        opSpec.candidates.push_back(std::move(cand));
        meta.choices.push_back({nullptr, *dst});
      } else if (auto assignOp = dyn_cast<AssignSchemeOp>(op)) {
        if (kernelAttr || kernelCandidatesAttr || schemeAttr) {
          return op.emitOpError(
              "mpc.assign_scheme cannot carry mpc.scheme, mpc.kernel, or "
              "mpc.kernel_candidates attributes");
        }
        if (anyTrackedOperand) {
          return op.emitOpError(
              "mpc.assign_scheme operand is already secret (use "
              "'mpc.convert_scheme' instead)");
        }
        std::optional<Scheme> dst = parseSchemeAttr(assignOp.getScheme());
        if (!dst) {
          return op.emitOpError() << "unknown mpc.scheme '"
                                  << assignOp.getScheme().getScheme() << "'";
        }
        SmallVector<std::optional<Scheme>> resSchemes = {*dst};
        SmallVector<Type> resTypes = {assignOp.getOutput().getType()};
        if (failed(ensureTrackedResults(resSchemes, resTypes,
                                        /*strictErrors=*/true,
                                        "assign_scheme"))) {
          return failure();
        }
        CandidateSpec cand;
        cand.name = "assign_scheme";
        cand.resultSchemes = {static_cast<SchemeId>(*dst)};
        cand.cost = {0.0, 0.0};
        opSpec.candidates.push_back(std::move(cand));
        meta.choices.push_back({nullptr, *dst});
      } else if (isa<InputOp, FromPublicOp>(op)) {
        if (kernelAttr || kernelCandidatesAttr || schemeAttr) {
          return op.emitOpError(
              "cannot carry mpc.scheme, mpc.kernel, or mpc.kernel_candidates "
              "attributes");
        }
        if (anyTrackedOperand) {
          return op.emitOpError("operand is already secret");
        }
        std::optional<Scheme> dst = getSchemeForType(op.getResult(0).getType());
        if (!dst) {
          return op.emitOpError(
              "uses an MPC type not supported by MPC partitioning");
        }
        SmallVector<std::optional<Scheme>> resSchemes = {*dst};
        SmallVector<Type> resTypes = {op.getResult(0).getType()};
        if (failed(ensureTrackedResults(resSchemes, resTypes,
                                        /*strictErrors=*/true,
                                        op.getName().getStringRef()))) {
          return failure();
        }
        CandidateSpec cand;
        cand.name = op.getName().getStringRef().str();
        cand.resultSchemes = {static_cast<SchemeId>(*dst)};
        cand.cost = {0.0, 0.0};
        opSpec.candidates.push_back(std::move(cand));
        meta.choices.push_back({nullptr, *dst});
      } else if (auto revealOp = dyn_cast<RevealOp>(op)) {
        if (kernelAttr || kernelCandidatesAttr || schemeAttr) {
          return op.emitOpError(
              "mpc.reveal cannot carry mpc.scheme, mpc.kernel, or "
              "mpc.kernel_candidates attributes");
        }
        if (!allOperandsTracked) {
          return op.emitOpError("mpc.reveal operand is not secret");
        }
        std::optional<Scheme> src =
            getSchemeForType(revealOp.getInput().getType());
        if (!src) {
          return op.emitOpError(
              "mpc.reveal uses an MPC type not supported by MPC partitioning");
        }
        CandidateSpec cand;
        cand.name = "reveal";
        cand.operandSchemes = {static_cast<SchemeId>(*src)};
        cand.cost = {0.0, 0.0};
        opSpec.candidates.push_back(std::move(cand));
        meta.choices.push_back({nullptr, *src});
      } else if (kernelAttr) {
        KernelOp kernel = symbolTable.lookupNearestSymbolFrom<KernelOp>(
            &op, kernelAttr.getKernel());
        if (!kernel) {
          return op.emitOpError()
                 << "pinned kernel '@" << kernelAttr.getKernel().getValue()
                 << "' not found";
        }
        if (failed(tryAddKernelCandidate(kernel, /*strictErrors=*/true))) {
          return failure();
        }
      } else if (kernelCandidatesAttr) {
        for (FlatSymbolRefAttr kernelRef : kernelCandidatesAttr.getKernels()) {
          KernelOp kernel =
              symbolTable.lookupNearestSymbolFrom<KernelOp>(&op, kernelRef);
          if (!kernel) {
            return op.emitOpError() << "candidate kernel '@"
                                    << kernelRef.getValue() << "' not found";
          }
          if (failed(tryAddKernelCandidate(kernel, /*strictErrors=*/true))) {
            return failure();
          }
        }
      } else if (schemeAttr) {
        std::optional<Scheme> pinnedScheme = parseSchemeAttr(schemeAttr);
        if (!pinnedScheme) {
          return op.emitOpError()
                 << "unknown mpc.scheme '" << schemeAttr.getScheme() << "'";
        }
        if (linalgOp) {
          SmallVector<int64_t> ranges = linalgOp.getStaticLoopRanges();
          if (llvm::any_of(ranges, ShapedType::isDynamic)) {
            return op.emitOpError(
                "linalg op with dynamic loop bounds is not supported in MPC "
                "partitioning");
          }
        }
        if (!opSupportsBuiltInScheme(*pinnedScheme)) {
          return op.emitOpError()
                 << "cannot be implemented with built-in scheme '"
                 << schemeName(*pinnedScheme)
                 << "' (consider providing an mpc.kernel)";
        }
        if (!allOperandsTracked && ((!isBuiltinArithOp(op) && !linalgOp &&
                                     !isStructuralTensorOp(&op)) ||
                                    !publicOperandsValidForBuiltin)) {
          return op.emitOpError()
                 << "op with mpc.scheme has an unsupported public operand that "
                    "cannot be promoted into an MPC scheme";
        }
        if (failed(addUniformBuiltinCandidate(*pinnedScheme))) {
          return failure();
        }
      } else if (auto convOp = dyn_cast<ConvertOp>(op)) {
        if (!allOperandsTracked) {
          return op.emitOpError("mpc.convert operand is not secret");
        }
        auto src = getSchemeForType(convOp.getInput().getType());
        auto dst = getSchemeForType(convOp.getOutput().getType());
        if (!src || !dst) {
          return op.emitOpError(
              "mpc.convert uses an MPC type not supported by MPC "
              "partitioning");
        }
        SmallVector<std::optional<Scheme>> resSchemes = {*dst};
        SmallVector<Type> resTypes = {convOp.getOutput().getType()};
        if (failed(ensureTrackedResults(resSchemes, resTypes,
                                        /*strictErrors=*/true, "convert"))) {
          return failure();
        }
        CandidateSpec cand;
        cand.name = "convert";
        cand.operandSchemes = {static_cast<SchemeId>(*src)};
        cand.resultSchemes = {static_cast<SchemeId>(*dst)};
        cand.cost = scaleCost(getConversionCost(*src, *dst, bitWidth, options),
                              blockWeight * opNumElems, opLatWeight);
        cand.activationIds = getConversionActivationIds(*src, *dst, options);
        opSpec.candidates.push_back(std::move(cand));
        meta.choices.push_back({nullptr, *dst});
      } else {
        // Unpinned op: collect any built-in candidates (supporting mixed
        // secret/public operands on built-in arith, structural tensor, and
        // linalg ops) plus any matching module-level `mpc.kernel ... for
        // "<op>"`.
        if (linalgOp) {
          SmallVector<int64_t> ranges = linalgOp.getStaticLoopRanges();
          if (llvm::any_of(ranges, ShapedType::isDynamic)) {
            return op.emitOpError(
                "linalg op with dynamic loop bounds is not supported in MPC "
                "partitioning");
          }
        }
        bool canUseBuiltin =
            allOperandsTracked ||
            ((isBuiltinArithOp(op) || linalgOp || isStructuralTensorOp(&op)) &&
             publicOperandsValidForBuiltin);
        if (canUseBuiltin) {
          for (Scheme s : {Scheme::kSecretSharing, Scheme::kGarbledCircuit}) {
            if (opSupportsBuiltInScheme(s)) {
              if (failed(addUniformBuiltinCandidate(s))) return failure();
            }
          }
        }
        auto it = targetOpKernels.find(op.getName().getStringRef());
        if (it != targetOpKernels.end()) {
          for (KernelOp kernel : it->second) {
            FailureOr<bool> ok =
                tryAddKernelCandidate(kernel, /*strictErrors=*/false);
            if (failed(ok)) return failure();
          }
        }
        if (opSpec.candidates.empty()) {
          if (!allOperandsTracked) {
            size_t firstPublic = 0;
            for (size_t m = 0; m < op.getNumOperands(); ++m) {
              if (meta.operandToTrackedIdx[m] < 0) {
                firstPublic = m;
                break;
              }
            }
            return op.emitOpError()
                   << "unpinned op mixes secret and public operands (operand #"
                   << firstPublic
                   << " is not secret), which is not supported for this op in "
                      "MPC partitioning (consider pinning it to an mpc.kernel)";
          }
          return op.emitOpError()
                 << "unsupported secret operation in MPC partitioning "
                    "(consider pinning it to an mpc.kernel)";
        }
      }

      problem.ops.push_back(std::move(opSpec));
      builtOps.push_back(std::move(meta));
      partition.orderedOps.push_back(&op);
    }
    return success();
  };

  if (failed(visitBlock(funcOp.front(), /*insideGeneric=*/false))) {
    return failure();
  }

  std::string debugModel;
  std::string* debugModelPtr = nullptr;
  LLVM_DEBUG({ debugModelPtr = &debugModel; });

  PartitionSolution sol = solvePartitionProblem(problem, debugModelPtr);
  LLVM_DEBUG({
    llvm::dbgs() << "=== MPCPartitionSolver model for @" << funcOp.getSymName()
                 << " ===\n"
                 << debugModel << "=== end model ===\n";
  });

  if (!sol.feasible) {
    return funcOp.emitOpError()
           << "failed to solve MPC partitioning problem: " << sol.statusMessage;
  }

  // Decode solver output back to MLIR values and operations.
  partition.totalBandwidth = sol.totalBandwidth;
  partition.totalMakespan = sol.totalMakespan;
  partition.totalCompute = sol.totalCompute;
  partition.totalLatency = sol.totalLatency;
  partition.objectiveValue = sol.objectiveValue;

  for (ValueId v = 0; v < static_cast<ValueId>(idToValue.size()); ++v) {
    Value val = idToValue[v];
    Scheme native = static_cast<Scheme>(sol.valueNativeScheme[v]);
    partition.valueNativeScheme[val] = native;
    allValueSchemes[val] = native;

    SmallVector<Scheme, 2> convs;
    for (SchemeId dst : sol.valueConversions[v]) {
      convs.push_back(static_cast<Scheme>(dst));
    }
    partition.valueConversions[val] = convs;
    allValueConversions[val] = convs;
  }

  // Also expose scheme queries on aliased values (e.g. secret.generic block
  // arguments and results).
  for (const auto& [aliasVal, canonVal] : partition.canonicalValues) {
    auto schemeIt = partition.valueNativeScheme.find(canonVal);
    if (schemeIt != partition.valueNativeScheme.end()) {
      allValueSchemes[aliasVal] = schemeIt->second;
      allValueConversions[aliasVal] = partition.valueConversions[canonVal];
    }
  }

  for (OpId i = 0; i < static_cast<OpId>(builtOps.size()); ++i) {
    const BuiltOpMeta& meta = builtOps[i];
    int chosenK = sol.opCandidate[i];
    const CandidateSpec& chosenCand = problem.ops[i].candidates[chosenK];

    OpAssignment assign;
    assign.selectedKernel = meta.choices[chosenK].kernel;
    assign.scheme = meta.choices[chosenK].scheme;
    bool usingBuiltin = !assign.selectedKernel && assign.scheme.has_value();
    assign.operandSchemes.resize(meta.op->getNumOperands());
    for (size_t m = 0; m < meta.operandToTrackedIdx.size(); ++m) {
      int trackedIdx = meta.operandToTrackedIdx[m];
      if (trackedIdx >= 0) {
        assign.operandSchemes[m] =
            static_cast<Scheme>(chosenCand.operandSchemes[trackedIdx]);
      } else if (usingBuiltin && meta.promotePublicOperands[m]) {
        assign.operandSchemes[m] = *assign.scheme;
      }
    }
    for (auto [capCanon, trackedIdx] : meta.capturedTrackedOperands) {
      assign.capturedValueSchemes[capCanon] =
          static_cast<Scheme>(chosenCand.operandSchemes[trackedIdx]);
    }
    assign.resultSchemes.resize(meta.op->getNumResults());
    for (size_t r = 0; r < meta.resultToTrackedIdx.size(); ++r) {
      int trackedIdx = meta.resultToTrackedIdx[r];
      if (trackedIdx >= 0) {
        assign.resultSchemes[r] =
            static_cast<Scheme>(chosenCand.resultSchemes[trackedIdx]);
      }
    }

    partition.opAssignments[meta.op] = assign;
    allOpAssignments[meta.op] = std::move(assign);
  }

  analyzedFunctions.push_back(funcOp);
  partitions[funcOp.getOperation()] = std::move(partition);
  return success();
}

const FunctionPartition* MPCPartitionAnalysis::getPartition(
    func::FuncOp funcOp) const {
  auto it = partitions.find(funcOp.getOperation());
  return it != partitions.end() ? &it->second : nullptr;
}

std::optional<Scheme> MPCPartitionAnalysis::getScheme(Value value) const {
  auto it = allValueSchemes.find(value);
  return it != allValueSchemes.end() ? std::optional<Scheme>(it->second)
                                     : std::nullopt;
}

std::optional<Scheme> MPCPartitionAnalysis::getScheme(Operation* op) const {
  auto it = allOpAssignments.find(op);
  if (it == allOpAssignments.end()) return std::nullopt;
  return it->second.scheme;
}

KernelOp MPCPartitionAnalysis::getSelectedKernel(Operation* op) const {
  auto it = allOpAssignments.find(op);
  if (it == allOpAssignments.end()) return nullptr;
  return it->second.selectedKernel;
}

llvm::ArrayRef<Scheme> MPCPartitionAnalysis::getConversions(Value value) const {
  auto it = allValueConversions.find(value);
  if (it == allValueConversions.end()) return {};
  return it->second;
}

void MPCPartitionAnalysis::printSolution(llvm::raw_ostream& os) const {
  for (func::FuncOp funcOp : analyzedFunctions) {
    const FunctionPartition* part = getPartition(funcOp);
    if (!part) continue;
    os << "MPC partition for @" << funcOp.getSymName()
       << " (objective=" << part->objectiveValue
       << ", bandwidth=" << part->totalBandwidth
       << ", latency=" << part->totalLatency
       << ", makespan=" << part->totalMakespan
       << ", compute=" << part->totalCompute << "):\n";
    for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
      auto it = part->valueNativeScheme.find(arg);
      if (it == part->valueNativeScheme.end()) continue;
      os << "  arg" << idx << ": " << schemeName(it->second);
      auto convIt = part->valueConversions.find(arg);
      if (convIt != part->valueConversions.end() && !convIt->second.empty()) {
        os << " [convert ->";
        for (Scheme dst : convIt->second) os << " " << schemeName(dst);
        os << "]";
      }
      os << "\n";
    }
    for (Operation* op : part->orderedOps) {
      const OpAssignment& assign = part->opAssignments.at(op);
      os << "  " << op->getName() << " -> ";
      if (assign.selectedKernel) {
        KernelOp kernel = assign.selectedKernel;
        os << "kernel @" << kernel.getSymName();
      } else if (assign.scheme.has_value()) {
        os << schemeName(*assign.scheme);
      }
      for (OpResult res : op->getResults()) {
        auto convIt = part->valueConversions.find(res);
        if (convIt != part->valueConversions.end() && !convIt->second.empty()) {
          os << " [convert res#" << res.getResultNumber() << " ->";
          for (Scheme dst : convIt->second) os << " " << schemeName(dst);
          os << "]";
        }
      }
      os << "\n";
    }
  }
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
