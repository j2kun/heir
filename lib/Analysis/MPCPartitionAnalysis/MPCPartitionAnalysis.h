#ifndef LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONANALYSIS_H_
#define LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONANALYSIS_H_

#include <optional>

#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionSolver.h"
#include "lib/Analysis/MPCPartitionAnalysis/MPCSchemes.h"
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

// Cost model parameters calibrated against upstream ABY (128-bit security,
// OT-based arithmetic multiplication triples, half-gate Yao garbled circuits).
// Bandwidth is measured in bits; latency and compute are in microseconds.
struct CostModelOptions {
  // Weight alpha on total time (makespan + compute + activation setup, in us)
  // in the objective (alpha * T + beta * B).
  double latencyWeight = 1.0;
  // Weight beta on total bandwidth B (bits) in (alpha * T + beta * B),
  // corresponding to 1 / link_bandwidth_bits_per_us. Default 0.01 models a
  // 100 Mbps LAN (0.01 us/bit); use 0.001 for 1 Gbps LAN or 0.0001 for
  // localhost loopback.
  double bandwidthWeight = 0.01;
  // Critical-path latency (us) of one interactive online communication round
  // (e.g., 500 us for a 0.5 ms LAN RTT, ~80 us for localhost TCP, 20000 us for
  // a 20 ms WAN RTT).
  double roundLatency = 500.0;
  // Additive local CPU time (us) per non-free Yao AND gate (garbling +
  // evaluation). Calibrated from ABY microbenchmarks (~0.41 us setup +
  // ~0.23 us online = 0.64 us/AND).
  double andGateLatency = 0.64;
  // Additive OT-extension setup CPU time (us) per bit of an arithmetic
  // multiplication triple (~0.20 * N us per N-bit secret*secret mul).
  double arithMulComputeLatency = 0.20;
  // Additive CPU compute time (us) per bit for A->Y and Y->A conversions.
  double a2yComputeLatency = 0.90;
  double y2aComputeLatency = 0.30;
  // Whether to include one-time fixed protocol/OT-extension activation floors
  // (modeling ABY's 128-OT IKNP batching floor and per-sharing setup time).
  bool enableActivationCosts = true;
  double arithActivationBandwidth = 24576.0;
  double arithActivationLatency = 550.0;
  double yaoActivationBandwidth = 28672.0;
  double yaoActivationLatency = 600.0;
  double a2yActivationLatency = 180.0;
  double y2aActivationBandwidth = 24576.0;
  double y2aActivationLatency = 450.0;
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
// When `hasPublicOperand` is true, secret-sharing multiplication by a public
// value is modeled as local (zero bandwidth and zero rounds).
Cost getBuiltinOpCost(Operation* op, Scheme scheme, unsigned bitWidth,
                      const CostModelOptions& options,
                      bool hasPublicOperand = false);

// Selected implementation for one tracked operation.
struct OpAssignment {
  // Non-null when this op is implemented by an `mpc.kernel` (either pinned via
  // `mpc.kernel`, chosen from `mpc.kernel_candidates`, or selected from a
  // module-level `mpc.kernel ... for "..."`).
  KernelOp selectedKernel = nullptr;
  // Selected built-in scheme when `!selectedKernel`.
  std::optional<Scheme> scheme;
  // Per-operand required scheme (nullopt for untracked public operands that do
  // not require promotion, such as indices or unused DPS init tensors).
  llvm::SmallVector<std::optional<Scheme>> operandSchemes;
  // Per-result produced scheme (nullopt for untracked public results).
  llvm::SmallVector<std::optional<Scheme>> resultSchemes;
  // Implicitly captured secret values used inside a region-bearing op (such as
  // `linalg.generic` or `tensor.pad`), mapped to their required scheme.
  llvm::DenseMap<Value, Scheme> capturedValueSchemes;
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
  double totalMakespan = 0.0;
  double totalCompute = 0.0;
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
  KernelOp getSelectedKernel(Operation* op) const;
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
