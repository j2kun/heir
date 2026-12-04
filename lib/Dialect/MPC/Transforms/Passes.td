#ifndef LIB_DIALECT_MPC_TRANSFORMS_PASSES_TD_
#define LIB_DIALECT_MPC_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def MPCPartition : Pass<"mpc-partition", "mlir::ModuleOp"> {
  let summary = "Partition secret computations across MPC schemes and kernels using an ILP solver";
  let description = [{
    This pass runs `MPCPartitionAnalysis` to select an MPC scheme
    (`secret_sharing` or `garbled_circuit`) or `mpc.kernel` for each secret
    operation in every function of the module, and records the decisions in the
    cleartext IR without lowering operations or changing value types.

    The assignment is chosen by an integer linear program that minimizes
    `latencyWeight * L + bandwidthWeight * B`, where `L` is the critical-path
    latency (makespan) and `B` is the total communication bandwidth of ops and
    scheme conversions.

    - Operations pinned with `{mpc.kernel = #mpc.kernel<@name>}` or
      `{mpc.scheme = #mpc.scheme<"...">}` are respected.
    - Operations with `{mpc.kernel_candidates = #mpc.kernel_candidates<[@k0, ...]>}`,
      or unpinned operations matching module-level `mpc.kernel ... for "<op>"`
      declarations, allow the solver to choose among competing kernel
      implementations and stamp the chosen `{mpc.kernel = #mpc.kernel<@chosen>}`.
    - Unpinned built-in `arith` operations (`addi`, `subi`, `muli`, `cmpi`,
      `select`) are annotated with `{mpc.scheme = #mpc.scheme<"...">}`.
    - Secret function arguments and results receive `{mpc.scheme = #mpc.scheme<"...">}`.
    - Where a value is produced in one scheme and consumed in another, a single
      shared `mpc.convert_scheme` (or `mpc.convert` for already-typed MPC
      values) is inserted at the conversion site chosen by the solver—hoisted
      out of loops when beneficial.
    - Structured control-flow ops implementing `RegionBranchOpInterface` (such
      as `scf.for`, `scf.if`, and `scf.while`) are supported when their control
      flow (conditions, loop bounds) is public.

    Run `--mpc-implement-kernels` afterward to materialize the annotations into
    concrete `secret_sharing`, `garbled_circuit`, and `mpc.convert` IR.
  }];

  let dependentDialects = [
    "mlir::heir::mpc::MPCDialect",
    "mlir::heir::secret_sharing::SecretSharingDialect",
    "mlir::heir::garbled_circuit::GarbledCircuitDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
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
           /*default=*/"0.64",
           "Additive local compute time (microseconds) per non-free Yao AND gate (ABY-calibrated).">,
    Option<"arithMulComputeLatency",
           "arith-mul-compute-latency",
           "double",
           /*default=*/"0.20",
           "Additive OT-extension setup time (microseconds per bit) for arithmetic multiplications.">,
    Option<"enableActivationCosts",
           "enable-activation-costs",
           "bool",
           /*default=*/"true",
           "Include one-time fixed protocol/OT-extension activation floors (ABY 128-OT chunking).">,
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

def MPCImplementKernels : Pass<"mpc-implement-kernels", "mlir::ModuleOp"> {
  let summary = "Lower MPC-annotated operations and kernels into concrete scheme dialects";
  let description = [{
    This pass materializes scheme and kernel annotations produced by
    `--mpc-partition` (or written by hand) into concrete `secret_sharing`,
    `garbled_circuit`, and `mpc.convert` operations and types.

    Unlike `--mpc-partition`, this pass performs no optimization and has no
    solver dependency. It verifies scheme consistency across all SSA edges,
    `RegionBranchOpInterface` boundaries, and function signatures:

    - Function arguments and results annotated with `mpc.scheme` are lowered to
      `!secret_sharing.additive<T>` or `!garbled_circuit.wires<T>`.
    - `mpc.convert_scheme` ops are lowered to `mpc.convert` (or folded away if
      source and destination schemes match).
    - Operations annotated with `{mpc.kernel = #mpc.kernel<@name>}` have the
      body of `@name` inlined in their place.
    - Operations annotated with `{mpc.scheme = #mpc.scheme<"...">}` are lowered
      to the corresponding `secret_sharing.*` or `garbled_circuit.*` op.
    - `secret.generic` regions are unwrapped, and `RegionBranchOpInterface` ops
      (`scf.for`, `scf.if`, `scf.while`, etc.) have their block-argument and
      result types updated from their incoming forwarding operands.
  }];

  let dependentDialects = [
    "mlir::heir::mpc::MPCDialect",
    "mlir::heir::secret_sharing::SecretSharingDialect",
    "mlir::heir::garbled_circuit::GarbledCircuitDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
  ];
}

#endif  // LIB_DIALECT_MPC_TRANSFORMS_PASSES_TD_
