#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionAnalysis.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionSolver.h"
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
#include "llvm/include/llvm/ADT/StringRef.h"               // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"             // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"               // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"         // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlow/Utils.h"     // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlowFramework.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"                // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"                   // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                    // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"                 // from @llvm-project
#include "mlir/include/mlir/Interfaces/ControlFlowInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/LoopLikeInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

#define DEBUG_TYPE "mpc-partition"

namespace mlir {
namespace heir {
namespace mpc {

namespace {

// Cap static trip counts so loop-weighted costs stay well within double
// precision for the ILP big-M calculations.
constexpr uint64_t kMaxStaticTripCount = 1000000ULL;

Cost scaleCost(Cost c, double weight) {
  return {c.bandwidth * weight, c.latency * weight};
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

// Unwraps `!secret.secret<T>` or `MPCTypeInterface` to the underlying
// signless integer cleartext type, or returns null if not a signless integer.
IntegerType getSignlessCleartextIntType(Type type) {
  if (auto secretTy = dyn_cast<secret::SecretType>(type)) {
    type = secretTy.getValueType();
  } else if (auto mpcTy = dyn_cast<MPCTypeInterface>(type)) {
    type = mpcTy.getCleartextType();
  }
  auto intTy = dyn_cast<IntegerType>(type);
  if (!intTy || !intTy.isSignless()) return nullptr;
  return intTy;
}

unsigned getOpBitWidth(Operation* op) {
  if (isa<arith::CmpIOp, garbled_circuit::CmpOp>(op)) {
    IntegerType lhsInt =
        getSignlessCleartextIntType(op->getOperand(0).getType());
    return lhsInt ? lhsInt.getWidth() : 32;
  }
  if (op->getNumResults() > 0) {
    IntegerType resInt =
        getSignlessCleartextIntType(op->getResult(0).getType());
    if (resInt) return resInt.getWidth();
  }
  if (op->getNumOperands() > 0) {
    IntegerType opdInt =
        getSignlessCleartextIntType(op->getOperand(0).getType());
    if (opdInt) return opdInt.getWidth();
  }
  return 32;
}

// Estimates the bandwidth (sum of body ops) and critical-path latency (longest
// dependency chain through the body) of an `mpc.kernel`.
Cost estimateKernelCost(KernelOp kernel, const CostModelOptions& options) {
  Block& body = kernel.getBody().front();
  DenseMap<Value, double> readyTime;
  for (BlockArgument arg : body.getArguments()) {
    readyTime[arg] = 0.0;
  }

  double totalBandwidth = 0.0;
  double maxLatency = 0.0;

  for (Operation& bodyOp : body.without_terminator()) {
    Cost opCost{0.0, 0.0};
    if (auto convOp = dyn_cast<ConvertOp>(bodyOp)) {
      auto src = getSchemeForType(convOp.getInput().getType());
      auto dst = getSchemeForType(convOp.getOutput().getType());
      IntegerType intTy =
          getSignlessCleartextIntType(convOp.getInput().getType());
      if (src && dst && intTy) {
        opCost = getConversionCost(*src, *dst, intTy.getWidth(), options);
      }
    } else if (isa<secret_sharing::AddOp, secret_sharing::SubOp,
                   secret_sharing::MulOp>(bodyOp)) {
      opCost = getBuiltinOpCost(&bodyOp, Scheme::kSecretSharing,
                                getOpBitWidth(&bodyOp), options);
    } else if (isa<garbled_circuit::AddOp, garbled_circuit::SubOp,
                   garbled_circuit::MulOp, garbled_circuit::CmpOp,
                   garbled_circuit::SelectOp>(bodyOp)) {
      opCost = getBuiltinOpCost(&bodyOp, Scheme::kGarbledCircuit,
                                getOpBitWidth(&bodyOp), options);
    }

    double start = 0.0;
    for (Value operand : bodyOp.getOperands()) {
      auto it = readyTime.find(operand);
      if (it != readyTime.end()) {
        start = std::max(start, it->second);
      }
    }
    double end = start + opCost.latency;
    totalBandwidth += opCost.bandwidth;
    maxLatency = std::max(maxLatency, end);
    for (Value result : bodyOp.getResults()) {
      readyTime[result] = end;
    }
  }

  return Cost{totalBandwidth, maxLatency};
}

bool functionTouchesSecretsOrMPC(func::FuncOp funcOp,
                                 const DataFlowSolver& solver) {
  for (BlockArgument arg : funcOp.getArguments()) {
    if (isSecret(arg, &solver) || isa<MPCTypeInterface>(arg.getType()) ||
        isa<secret::SecretType>(arg.getType())) {
      return true;
    }
  }
  bool found = false;
  funcOp.walk([&](Operation* op) {
    if (isa<secret::GenericOp>(op) ||
        op->hasAttr(MPCDialect::kKernelAttrName)) {
      found = true;
      return WalkResult::interrupt();
    }
    for (Type ty : op->getResultTypes()) {
      if (isa<MPCTypeInterface, secret::SecretType>(ty)) {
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

llvm::StringRef schemeName(Scheme scheme) {
  switch (scheme) {
    case Scheme::kSecretSharing:
      return "secret_sharing";
    case Scheme::kGarbledCircuit:
      return "garbled_circuit";
  }
  llvm_unreachable("unknown MPC scheme");
}

std::optional<Scheme> getSchemeForType(Type type) {
  if (isa<secret_sharing::AdditiveType>(type)) return Scheme::kSecretSharing;
  if (isa<garbled_circuit::WiresType>(type)) return Scheme::kGarbledCircuit;
  return std::nullopt;
}

Type getTypeForScheme(Type cleartextType, Scheme scheme) {
  MLIRContext* ctx = cleartextType.getContext();
  switch (scheme) {
    case Scheme::kSecretSharing:
      return secret_sharing::AdditiveType::get(ctx, cleartextType);
    case Scheme::kGarbledCircuit:
      return garbled_circuit::WiresType::get(ctx, cleartextType);
  }
  llvm_unreachable("unknown MPC scheme");
}

Cost getConversionCost(Scheme from, Scheme to, unsigned bitWidth,
                       const CostModelOptions& options) {
  if (from == to) return {0.0, 0.0};
  const double n = static_cast<double>(bitWidth);
  const double lambda = static_cast<double>(options.securityParameter);
  if (from == Scheme::kSecretSharing && to == Scheme::kGarbledCircuit) {
    // A -> Y: N OTs (~lambda * N) + N-bit garbled adder (~2 * lambda * N),
    // taking one communication round plus adder gate evaluations.
    return {3.0 * lambda * n,
            options.roundLatency + options.andGateLatency * n};
  }
  // Y -> A: N-bit garbled subtractor (~2 * lambda * N) + N-bit masked opening,
  // taking one communication round plus subtractor gate evaluations.
  return {(2.0 * lambda + 1.0) * n,
          options.roundLatency + options.andGateLatency * n};
}

Cost getBuiltinOpCost(Operation* op, Scheme scheme, unsigned bitWidth,
                      const CostModelOptions& options) {
  const double n = static_cast<double>(bitWidth);
  const double lambda = static_cast<double>(options.securityParameter);

  if (isa<arith::AddIOp, arith::SubIOp, secret_sharing::AddOp,
          secret_sharing::SubOp, garbled_circuit::AddOp,
          garbled_circuit::SubOp>(op)) {
    if (scheme == Scheme::kSecretSharing) {
      // Addition and subtraction on additive shares are local.
      return {0.0, 0.0};
    }
    // N-bit garbled ripple-carry adder/subtractor (~N AND gates).
    return {2.0 * lambda * n, options.andGateLatency * n};
  }

  if (isa<arith::MulIOp, secret_sharing::MulOp, garbled_circuit::MulOp>(op)) {
    if (scheme == Scheme::kSecretSharing) {
      // One multiplication triple (~lambda * N preprocessing + 4N online) and
      // one online round.
      return {lambda * n, options.roundLatency};
    }
    // N-bit garbled multiplier (~N^2 AND gates).
    return {2.0 * lambda * n * n, options.andGateLatency * n * n};
  }

  if (isa<arith::CmpIOp, garbled_circuit::CmpOp, arith::SelectOp,
          garbled_circuit::SelectOp>(op)) {
    // N-bit garbled comparator or multiplexer (~N AND gates).
    return {2.0 * lambda * n, options.andGateLatency * n};
  }

  return {0.0, 0.0};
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

  FunctionPartition partition;
  partition.funcOp = funcOp;

  DenseMap<Value, ValueId> valueToId;
  SmallVector<Value> idToValue;

  struct BuiltOpMeta {
    Operation* op = nullptr;
    KernelOp pinnedKernel = nullptr;
    // Candidate index -> Scheme (only populated when !pinnedKernel).
    SmallVector<Scheme, 2> candidateSchemes;
    // Maps each op operand index -> index in OpSpec::operands, or -1 if
    // untracked (public).
    SmallVector<int> operandToTrackedIdx;
    // Maps each op result index -> index in OpSpec::results, or -1 if
    // untracked (public).
    SmallVector<int> resultToTrackedIdx;
  };
  SmallVector<BuiltOpMeta> builtOps;

  auto getCanonical = [&](Value v) -> Value {
    return partition.getCanonicalValue(v);
  };

  auto addProblemValue = [&](Value val, unsigned bitWidth,
                             std::optional<Scheme> pinnedInputScheme,
                             double execWeight, std::string name) -> ValueId {
    ValueId id = static_cast<ValueId>(problem.values.size());
    ValueSpec spec;
    spec.name = std::move(name);
    if (pinnedInputScheme.has_value()) {
      spec.allowedInputSchemes = {static_cast<SchemeId>(*pinnedInputScheme)};
    }
    spec.conversions = {
        {static_cast<SchemeId>(Scheme::kSecretSharing),
         static_cast<SchemeId>(Scheme::kGarbledCircuit),
         scaleCost(
             getConversionCost(Scheme::kSecretSharing, Scheme::kGarbledCircuit,
                               bitWidth, options),
             execWeight)},
        {static_cast<SchemeId>(Scheme::kGarbledCircuit),
         static_cast<SchemeId>(Scheme::kSecretSharing),
         scaleCost(getConversionCost(Scheme::kGarbledCircuit,
                                     Scheme::kSecretSharing, bitWidth, options),
                   execWeight)},
    };
    problem.values.push_back(std::move(spec));
    valueToId[val] = id;
    idToValue.push_back(val);
    return id;
  };

  auto isValueSecret = [&](Value v) {
    return isSecret(v, &dataFlowSolver) || isa<MPCTypeInterface>(v.getType()) ||
           isa<secret::SecretType>(v.getType());
  };

  // 1. Register secret / MPC function arguments.
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    if (!isValueSecret(arg)) continue;

    IntegerType intTy = getSignlessCleartextIntType(arg.getType());
    if (!intTy) {
      return funcOp.emitOpError()
             << "secret argument #" << idx << " has type " << arg.getType()
             << ", but MPC partitioning currently supports only signless "
                "scalar integer types";
    }
    addProblemValue(arg, intTy.getWidth(), getSchemeForType(arg.getType()),
                    /*execWeight=*/1.0, "arg" + std::to_string(idx));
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
          if (it == valueToId.end()) continue;
          // If the function signature already specifies a concrete MPC return
          // type, preserve it as a required output scheme.
          if (auto existingScheme =
                  getSchemeForType(funcOp.getResultTypes()[resIdx])) {
            problem.values[it->second].requiredOutputScheme =
                static_cast<SchemeId>(*existingScheme);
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
            IntegerType intTy = getSignlessCleartextIntType(target.getType());
            if (!intTy) {
              return op.emitOpError()
                     << "secret successor input has type " << target.getType()
                     << ", but MPC partitioning currently supports only "
                        "signless scalar integer types";
            }
            double targetWeight = blockWeight;
            std::string targetName = op.getName().getStringRef().str();
            if (auto blockArg = dyn_cast<BlockArgument>(target)) {
              targetWeight =
                  getExecutionWeight(blockArg.getOwner()->getParent(),
                                     options.unknownLoopIterations);
              targetName += "_barg" + std::to_string(blockArg.getArgNumber());
            } else {
              auto opRes = cast<OpResult>(target);
              targetName += "_res" + std::to_string(opRes.getResultNumber());
            }
            ValueId id = addProblemValue(target, intTy.getWidth(),
                                         getSchemeForType(target.getType()),
                                         targetWeight, std::move(targetName));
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
          if (srcTracked != dstTracked) {
            return opd.getOwner()->emitOpError()
                   << "forwarding operand #" << opd.getOperandNumber()
                   << " mixes secret and public values across a "
                      "RegionBranchOpInterface boundary, which is not yet "
                      "supported in MPC partitioning";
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
      bool anyTrackedOperand = llvm::any_of(op.getOperands(), [&](Value v) {
        return valueToId.contains(getCanonical(v));
      });
      bool anyMPCType =
          llvm::any_of(op.getOperandTypes(),
                       [](Type t) { return isa<MPCTypeInterface>(t); }) ||
          llvm::any_of(op.getResultTypes(),
                       [](Type t) { return isa<MPCTypeInterface>(t); });

      // Skip purely public operations with no kernel pin.
      if (!kernelAttr && !anyTrackedOperand && !anyMPCType) {
        continue;
      }

      if (op.getNumRegions() > 0) {
        return op.emitOpError()
               << "region-bearing operation is not supported in MPC "
                  "partitioning";
      }

      OpSpec opSpec;
      opSpec.name = op.getName().getStringRef().str();
      BuiltOpMeta meta;
      meta.op = &op;
      meta.operandToTrackedIdx.assign(op.getNumOperands(), -1);
      meta.resultToTrackedIdx.assign(op.getNumResults(), -1);

      if (kernelAttr) {
        // Pinned operation: one fixed candidate derived from the kernel's
        // signature and body cost.
        KernelOp kernel = symbolTable.lookupNearestSymbolFrom<KernelOp>(
            &op, kernelAttr.getKernel());
        if (!kernel) {
          return op.emitOpError()
                 << "pinned kernel '@" << kernelAttr.getKernel().getValue()
                 << "' not found";
        }

        meta.pinnedKernel = kernel;
        FunctionType kernelTy = kernel.getFunctionType();
        CandidateSpec cand;
        cand.name = kernel.getSymName().str();

        for (auto [m, operand] : llvm::enumerate(op.getOperands())) {
          Value canon = getCanonical(operand);
          auto valIt = valueToId.find(canon);
          Type argTy = kernelTy.getInput(m);
          std::optional<Scheme> argScheme = getSchemeForType(argTy);

          if (valIt != valueToId.end()) {
            if (!argScheme.has_value()) {
              return op.emitOpError()
                     << "operand #" << m << " is secret, but pinned kernel '@"
                     << kernel.getSymName() << "' expects non-MPC type "
                     << argTy << " (implicit reveal is not supported)";
            }
            meta.operandToTrackedIdx[m] =
                static_cast<int>(opSpec.operands.size());
            opSpec.operands.push_back(valIt->second);
            cand.operandSchemes.push_back(static_cast<SchemeId>(*argScheme));
          } else if (argScheme.has_value()) {
            return op.emitOpError()
                   << "operand #" << m << " is not secret, but pinned kernel '@"
                   << kernel.getSymName() << "' expects MPC type " << argTy;
          }
        }

        for (auto [r, result] : llvm::enumerate(op.getResults())) {
          Type resTy = kernelTy.getResult(r);
          std::optional<Scheme> resScheme = getSchemeForType(resTy);
          if (!resScheme.has_value()) continue;

          IntegerType intTy = getSignlessCleartextIntType(resTy);
          if (!intTy) {
            return op.emitOpError()
                   << "result #" << r << " of pinned kernel '@"
                   << kernel.getSymName() << "' has unsupported type " << resTy;
          }
          ValueId resId = addProblemValue(
              result, intTy.getWidth(), std::nullopt, blockWeight,
              opSpec.name + "_r" + std::to_string(r));
          meta.resultToTrackedIdx[r] = static_cast<int>(opSpec.results.size());
          opSpec.results.push_back(resId);
          cand.resultSchemes.push_back(static_cast<SchemeId>(*resScheme));
        }

        cand.cost = scaleCost(estimateKernelCost(kernel, options), blockWeight);
        opSpec.candidates.push_back(std::move(cand));
      } else {
        // Unpinned operation: all operands must be tracked secret values.
        for (auto [m, operand] : llvm::enumerate(op.getOperands())) {
          Value canon = getCanonical(operand);
          auto valIt = valueToId.find(canon);
          if (valIt == valueToId.end()) {
            return op.emitOpError()
                   << "unpinned op mixes secret and public operands (operand #"
                   << m
                   << " is not secret), which is not yet supported in MPC "
                      "partitioning (consider pinning it to an mpc.kernel)";
          }
          meta.operandToTrackedIdx[m] =
              static_cast<int>(opSpec.operands.size());
          opSpec.operands.push_back(valIt->second);
        }

        for (auto [r, result] : llvm::enumerate(op.getResults())) {
          IntegerType intTy = getSignlessCleartextIntType(result.getType());
          if (!intTy) {
            return op.emitOpError()
                   << "result #" << r << " has type " << result.getType()
                   << ", but MPC partitioning currently supports only signless "
                      "scalar integer types";
          }
          ValueId resId = addProblemValue(
              result, intTy.getWidth(), std::nullopt, blockWeight,
              opSpec.name + "_r" + std::to_string(r));
          meta.resultToTrackedIdx[r] = static_cast<int>(opSpec.results.size());
          opSpec.results.push_back(resId);
        }

        unsigned bitWidth = getOpBitWidth(&op);
        auto addUniformCandidate = [&](Scheme scheme) {
          CandidateSpec cand;
          cand.name = schemeName(scheme).str();
          cand.operandSchemes.assign(opSpec.operands.size(),
                                     static_cast<SchemeId>(scheme));
          cand.resultSchemes.assign(opSpec.results.size(),
                                    static_cast<SchemeId>(scheme));
          cand.cost = scaleCost(
              getBuiltinOpCost(&op, scheme, bitWidth, options), blockWeight);
          opSpec.candidates.push_back(std::move(cand));
          meta.candidateSchemes.push_back(scheme);
        };

        if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) {
          addUniformCandidate(Scheme::kSecretSharing);
          addUniformCandidate(Scheme::kGarbledCircuit);
        } else if (isa<arith::CmpIOp, arith::SelectOp>(op)) {
          addUniformCandidate(Scheme::kGarbledCircuit);
        } else if (isa<secret_sharing::AddOp, secret_sharing::SubOp,
                       secret_sharing::MulOp>(op)) {
          addUniformCandidate(Scheme::kSecretSharing);
        } else if (isa<garbled_circuit::AddOp, garbled_circuit::SubOp,
                       garbled_circuit::MulOp, garbled_circuit::CmpOp,
                       garbled_circuit::SelectOp>(op)) {
          addUniformCandidate(Scheme::kGarbledCircuit);
        } else if (auto convOp = dyn_cast<ConvertOp>(op)) {
          auto src = getSchemeForType(convOp.getInput().getType());
          auto dst = getSchemeForType(convOp.getOutput().getType());
          if (!src || !dst) {
            return op.emitOpError(
                "mpc.convert uses an MPC type not supported by MPC "
                "partitioning");
          }
          CandidateSpec cand;
          cand.name = "convert";
          cand.operandSchemes = {static_cast<SchemeId>(*src)};
          cand.resultSchemes = {static_cast<SchemeId>(*dst)};
          cand.cost = scaleCost(
              getConversionCost(*src, *dst, bitWidth, options), blockWeight);
          opSpec.candidates.push_back(std::move(cand));
          meta.candidateSchemes.push_back(*dst);
        } else {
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
    assign.pinnedKernel = meta.pinnedKernel;
    if (!meta.pinnedKernel) {
      assign.scheme = meta.candidateSchemes[chosenK];
    }
    assign.operandSchemes.resize(meta.op->getNumOperands());
    for (size_t m = 0; m < meta.operandToTrackedIdx.size(); ++m) {
      int trackedIdx = meta.operandToTrackedIdx[m];
      if (trackedIdx >= 0) {
        assign.operandSchemes[m] =
            static_cast<Scheme>(chosenCand.operandSchemes[trackedIdx]);
      }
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

KernelOp MPCPartitionAnalysis::getPinnedKernel(Operation* op) const {
  auto it = allOpAssignments.find(op);
  if (it == allOpAssignments.end()) return nullptr;
  return it->second.pinnedKernel;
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
       << ", latency=" << part->totalLatency << "):\n";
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
      if (assign.pinnedKernel) {
        KernelOp kernel = assign.pinnedKernel;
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
