#ifndef LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONSOLVER_H_
#define LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONSOLVER_H_

#include <optional>
#include <string>
#include <vector>

namespace mlir {
namespace heir {
namespace mpc {

using SchemeId = int;
using ValueId = int;
using OpId = int;

// Cost of executing one op implementation, one value conversion, or one fixed
// protocol activation.
struct Cost {
  // Communication bandwidth (bits), additive across all selected ops,
  // conversions, and triggered activations.
  double bandwidth = 0.0;
  // Critical-path interactive/round latency (us), combined via makespan across
  // acyclic dataflow dependencies.
  double latency = 0.0;
  // Additive local compute / setup time (us), e.g., single-core garbling or
  // OT-extension work that accumulates across parallel gates.
  double compute = 0.0;
};

// Fixed one-time cost charged at most once per function if ANY op candidate or
// conversion referencing this activation is selected. Models fixed protocol
// initialization and OT-extension batching floors (e.g., ABY's 128-OT chunk).
struct ActivationSpec {
  std::string name;
  Cost cost;
};

// An allowed conversion of a value from `fromScheme` to `toScheme`.
struct ConversionSpec {
  SchemeId fromScheme = 0;
  SchemeId toScheme = 0;
  Cost cost;
  // Indices into `PartitionProblem::activations` triggered if this conversion
  // is taken.
  std::vector<int> activationIds;
};

// Specification of one SSA value in the partitioning problem (an input value,
// a control-flow successor input, or a result produced by an OpSpec).
struct ValueSpec {
  std::string name;
  // For non-produced values (inputs and control-flow successor inputs),
  // restricts the native scheme in which the value may be materialized. Empty
  // means any scheme in [0, numSchemes). Ignored for values produced by an op.
  std::vector<SchemeId> allowedInputSchemes;
  // If set, the value must be available in this scheme at the output boundary,
  // triggering a conversion if its native scheme differs.
  std::optional<SchemeId> requiredOutputScheme;
  // Allowed conversions out of this value (already weighted by execution
  // multiplicity, e.g. enclosing loop trip count). Any distinct pair
  // (from, to) not listed here is forbidden for this value.
  std::vector<ConversionSpec> conversions;
};

// One candidate implementation (protocol or pinned kernel) for an OpSpec.
struct CandidateSpec {
  std::string name;
  // Required scheme for each operand of the owning op.
  std::vector<SchemeId> operandSchemes;
  // Native scheme produced for each result of the owning op.
  std::vector<SchemeId> resultSchemes;
  // Cost of executing this candidate (already weighted by execution
  // multiplicity when inside a loop).
  Cost cost;
  // Indices into `PartitionProblem::activations` triggered if this candidate
  // is selected.
  std::vector<int> activationIds;
};

// One operation in the partitioning graph.
struct OpSpec {
  std::string name;
  std::vector<ValueId> operands;
  std::vector<ValueId> results;
  std::vector<CandidateSpec> candidates;
};

// A control-flow forwarding edge (e.g. scf.for init/yield, scf.if yield,
// scf.while entry/condition/yield) requiring `source` to be available in
// whatever native scheme `target` chooses:
//   for all s: need[source, s] >= x[target, s].
struct ForwardEdge {
  ValueId source = -1;
  ValueId target = -1;
  // False for loop backedges so latency timestamps remain acyclic while scheme
  // demand and conversion costs are still enforced.
  bool isAcyclicDependency = true;
};

// A scheme-selection / partitioning optimization problem, independent of MLIR.
//
// Each op selects one candidate implementation. Each value has one native
// scheme (chosen per linked group for non-produced values, or determined by
// the producer's selected candidate). If one or more consumers, forwarding
// edges, or `requiredOutputScheme` need a value in a scheme different from its
// native scheme, a single shared conversion is charged for that
// (value, native -> target) pair.
//
// Objective: minimize `latencyWeight * L + bandwidthWeight * B`, where `B` is
// the sum of op and conversion bandwidths, and `L` is the critical-path
// latency (makespan) across acyclic dependencies and conversions.
struct PartitionProblem {
  int numSchemes = 0;
  std::vector<std::string> schemeNames;
  std::vector<ValueSpec> values;
  std::vector<OpSpec> ops;
  // Groups of non-produced values that must share one materialized native
  // scheme (e.g. a loop's iter_arg and result). Each member keeps its own
  // ValueId, conversion costs, and demand so conversions can land at the
  // cheapest site (such as outside the loop rather than inside it).
  std::vector<std::vector<ValueId>> linkedValueGroups;
  // Control-flow forwarding edges from operand values to successor inputs.
  std::vector<ForwardEdge> forwardEdges;
  // Optional fixed one-time activation costs triggered by candidates and
  // conversions.
  std::vector<ActivationSpec> activations;
  double latencyWeight = 1.0;
  double bandwidthWeight = 1.0;
};

struct PartitionSolution {
  bool feasible = false;
  bool optimal = false;
  std::string statusMessage;

  // Chosen native scheme for each ValueId.
  std::vector<SchemeId> valueNativeScheme;
  // Chosen candidate index (into OpSpec::candidates) for each OpId.
  std::vector<int> opCandidate;
  // For each ValueId, distinct destination schemes (different from its native
  // scheme) to which the value must be converted, sorted ascending.
  std::vector<std::vector<SchemeId>> valueConversions;
  // Sorted indices into `PartitionProblem::activations` that were triggered.
  std::vector<int> triggeredActivations;

  // Exact (unweighted, tie-breaker excluded) total bandwidth, critical-path
  // makespan, additive compute/setup time, and total latency
  // (`totalMakespan + totalCompute`) of the decoded solution.
  double totalBandwidth = 0.0;
  double totalMakespan = 0.0;
  double totalCompute = 0.0;
  double totalLatency = 0.0;
  // latencyWeight * totalLatency + bandwidthWeight * totalBandwidth.
  double objectiveValue = 0.0;

  // Earliest-start schedule times for each op under the chosen solution.
  std::vector<double> opStartTime;
  std::vector<double> opEndTime;
};

// Solves `problem` via integer linear programming (OR-Tools MathOpt / SCIP).
// If `debugModelOut` is non-null, writes the generated ILP text to it.
PartitionSolution solvePartitionProblem(const PartitionProblem& problem,
                                        std::string* debugModelOut = nullptr);

}  // namespace mpc
}  // namespace heir
}  // namespace mlir

#endif  // LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCPARTITIONSOLVER_H_
