#ifndef LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONANALYSIS_H_
#define LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONANALYSIS_H_

#include <optional>

#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionSolver.h"
#include "lib/Dialect/MPC/IR/MPCOps.h"
#include "llvm/include/llvm/ADT/ArrayRef.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace llvm {
class raw_ostream;
}

namespace mlir {
namespace heir {
namespace mpc {

enum class Scheme : int {
  kSecretSharing = 0,
  kGarbledCircuit = 1,
};

constexpr int kNumSchemes = 2;

llvm::StringRef schemeName(Scheme scheme);

// Maps an MPC scheme type (`!secret_sharing.additive<...>` or
// `!garbled_circuit.wires<...>`) to its Scheme, or nullopt for other types.
std::optional<Scheme> getSchemeForType(Type type);

// Constructs the MPC representation type for `cleartextType` in `scheme`.
Type getTypeForScheme(Type cleartextType, Scheme scheme);

// Analytical cost model parameters for the prototype 2PC schemes.
// Bandwidth is estimated in bits; latency is estimated in microseconds.
struct CostModelOptions {
  // Weight alpha on critical-path latency L in (alpha * L + beta * B).
  double latencyWeight = 1.0;
  // Weight beta on total bandwidth B in (alpha * L + beta * B). Default 0.01
  // corresponds roughly to 100 Mbps (0.01 us/bit).
  double bandwidthWeight = 0.01;
  // Latency (us) of one interactive communication round.
  double roundLatency = 500.0;
  // Local latency (us) per non-free AND gate in a garbled circuit.
  double andGateLatency = 0.05;
  // Computational security parameter lambda (bits).
  int securityParameter = 128;
  // Assumed trip count for loops without a statically known trip count, used
  // to weight in-loop ops and conversions so conversions hoist out of loops.
  double unknownLoopIterations = 1000.0;
};

// Analytical estimate of converting a `bitWidth`-bit secret integer from
// `from` to `to`.
Cost getConversionCost(Scheme from, Scheme to, unsigned bitWidth,
                       const CostModelOptions& options);

// Analytical estimate of running `op` in `scheme` on `bitWidth`-bit integers.
Cost getBuiltinOpCost(Operation* op, Scheme scheme, unsigned bitWidth,
                      const CostModelOptions& options);

// Selected implementation for one tracked operation.
struct OpAssignment {
  // Non-null when this op was pinned to a user-provided `mpc.kernel`.
  KernelOp pinnedKernel = nullptr;
  // Selected scheme when `!pinnedKernel`.
  std::optional<Scheme> scheme;
  // Per-operand required scheme (nullopt for untracked public operands).
  llvm::SmallVector<std::optional<Scheme>> operandSchemes;
  // Per-result produced scheme (nullopt for untracked public results).
  llvm::SmallVector<std::optional<Scheme>> resultSchemes;
};

// Partitioning solution for one `func.func`.
struct FunctionPartition {
  func::FuncOp funcOp;
  // Maps values that transparently forward another value (e.g. secret.generic
  // block arguments and results) to their canonical value in the solver.
  llvm::DenseMap<Value, Value> canonicalValues;
  // Canonical tracked secret values -> native scheme.
  llvm::DenseMap<Value, Scheme> valueNativeScheme;
  // Canonical tracked secret values -> distinct schemes to convert to.
  llvm::DenseMap<Value, llvm::SmallVector<Scheme, 2>> valueConversions;
  // Tracked operations in program order.
  llvm::SmallVector<Operation*> orderedOps;
  llvm::DenseMap<Operation*, OpAssignment> opAssignments;

  double totalBandwidth = 0.0;
  double totalLatency = 0.0;
  double objectiveValue = 0.0;

  Value getCanonicalValue(Value value) const {
    auto it = canonicalValues.find(value);
    return it != canonicalValues.end() ? it->second : value;
  }
};

// MLIR analysis wrapping `solvePartitionProblem`. Extracts a partitioning DAG
// from each function under `rootOp` (respecting pinned `mpc.kernel` ops and
// handling both `{secret.secret}` function arguments and `secret.generic`),
// solves the ILP, and exposes the per-op and per-value scheme assignments.
class MPCPartitionAnalysis {
 public:
  explicit MPCPartitionAnalysis(Operation* op,
                                const CostModelOptions& options = {})
      : rootOp(op), options(options) {}
  ~MPCPartitionAnalysis() = default;

  LogicalResult solve();

  const FunctionPartition* getPartition(func::FuncOp funcOp) const;
  std::optional<Scheme> getScheme(Value value) const;
  std::optional<Scheme> getScheme(Operation* op) const;
  KernelOp getPinnedKernel(Operation* op) const;
  llvm::ArrayRef<Scheme> getConversions(Value value) const;

  void printSolution(llvm::raw_ostream& os) const;

 private:
  LogicalResult analyzeFunction(func::FuncOp funcOp,
                                SymbolTableCollection& symbolTable);

  Operation* rootOp;
  CostModelOptions options;
  llvm::SmallVector<func::FuncOp> analyzedFunctions;
  llvm::DenseMap<Operation*, FunctionPartition> partitions;
  llvm::DenseMap<Value, Scheme> allValueSchemes;
  llvm::DenseMap<Value, llvm::SmallVector<Scheme, 2>> allValueConversions;
  llvm::DenseMap<Operation*, OpAssignment> allOpAssignments;
};

}  // namespace mpc
}  // namespace heir
}  // namespace mlir

#endif  // LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONANALYSIS_H_
