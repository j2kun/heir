#ifndef LIB_DIALECT_MPC_TRANSFORMS_PASSES_TD_
#define LIB_DIALECT_MPC_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def MPCPartition : Pass<"mpc-partition", "mlir::ModuleOp"> {
  let summary = "Partition secret computations across MPC schemes using an ILP solver";
  let description = [{
    This pass runs `MPCPartitionAnalysis` to assign an MPC scheme
    (`secret_sharing` or `garbled_circuit`) to each secret operation in every
    function of the module, and rewrites the IR into the chosen scheme dialects.

    The assignment is chosen by an integer linear program that minimizes
    `latencyWeight * L + bandwidthWeight * B`, where `L` is the critical-path
    latency (makespan) and `B` is the total communication bandwidth of ops and
    scheme conversions.

    - Operations pinned with `{mpc.kernel = #mpc.kernel<@name>}` are respected:
      the solver fixes their operand and result representations to the kernel's
      signature and charges the kernel body's cost, and this pass inlines the
      kernel body in place of the pinned operation.
    - Unpinned `arith` operations (`addi`, `subi`, `muli`, `cmpi`, `select`) are
      lowered to `secret_sharing` or `garbled_circuit` ops according to the ILP
      solution.
    - Where a value is produced in one scheme and consumed in another, a single
      shared `mpc.convert` is inserted.
    - Functions may express secret inputs either via `{secret.secret}` argument
      attributes or via `!secret.secret<iN>` types wrapped in `secret.generic`;
      in the latter case `secret.generic` regions are unwrapped.
    - Structured control-flow ops implementing `RegionBranchOpInterface` (such
      as `scf.for`, `scf.if`, and `scf.while`) are supported when their control
      flow (conditions, loop bounds) is public: successor-input groups share a
      single materialized scheme, and in-loop ops and conversions are weighted
      by the enclosing loop trip count so conversions hoist out of loops.
  }];

  let dependentDialects = [
    "mlir::heir::mpc::MPCDialect",
    "mlir::heir::secret_sharing::SecretSharingDialect",
    "mlir::heir::garbled_circuit::GarbledCircuitDialect",
  ];

  let options = [
    Option<"latencyWeight",
           "latency-weight",
           "double",
           /*default=*/"1.0",
           "Weight alpha on critical-path latency L in the objective alpha * L + beta * B.">,
    Option<"bandwidthWeight",
           "bandwidth-weight",
           "double",
           /*default=*/"0.01",
           "Weight beta on total bandwidth B (bits) in the objective alpha * L + beta * B.">,
    Option<"roundLatency",
           "round-latency",
           "double",
           /*default=*/"500.0",
           "Latency (microseconds) of one interactive communication round.">,
    Option<"andGateLatency",
           "and-gate-latency",
           "double",
           /*default=*/"0.05",
           "Local latency (microseconds) per non-free AND gate in a garbled circuit.">,
    Option<"securityParameter",
           "security-parameter",
           "int",
           /*default=*/"128",
           "Computational security parameter lambda (bits) used for bandwidth estimates.">,
    Option<"unknownLoopIterations",
           "unknown-loop-iterations",
           "double",
           /*default=*/"1000.0",
           "Assumed trip count for loops without a statically known trip count.">,
  ];
}

#endif  // LIB_DIALECT_MPC_TRANSFORMS_PASSES_TD_
