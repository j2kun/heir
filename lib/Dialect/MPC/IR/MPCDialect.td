#ifndef LIB_DIALECT_MPC_IR_MPCDIALECT_TD_
#define LIB_DIALECT_MPC_IR_MPCDIALECT_TD_

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def MPC_Dialect : Dialect {
  let name = "mpc";
  let summary = "Scheme-agnostic structure for multi-party computation";
  let description = [{
    The `mpc` dialect holds the parts of a multi-party computation that do not
    belong to any one MPC scheme.

    Each scheme has its own dialect, with its own types and operations, such as
    `secret_sharing` and `garbled_circuit`. Those dialects are independent of
    one another. This dialect provides what is needed to combine them:

    - `MPCTypeInterface`, which every scheme's types implement.
    - `mpc.convert`, which moves a secret value from one scheme's
      representation to another's.
    - `mpc.kernel`, a named implementation of one operation in terms of the
      scheme dialects, together with the `#mpc.kernel` attribute that a user
      attaches to an operation to say which kernel must implement it.

    Nothing in this dialect yet models the parties of a protocol or which party
    holds which input.
  }];

  let extraClassDeclaration = [{
    /// Name of the attribute that pins (or selects) the `mpc.kernel` that
    /// implements an operation. Its value is a `#mpc.kernel` attribute.
    constexpr const static ::llvm::StringLiteral
        kKernelAttrName = "mpc.kernel";

    /// Name of the attribute that lists candidate `mpc.kernel` implementations
    /// for an operation so the partitioning solver may choose among them. Its
    /// value is a `#mpc.kernel_candidates` attribute.
    constexpr const static ::llvm::StringLiteral
        kKernelCandidatesAttrName = "mpc.kernel_candidates";

    /// Name of the attribute that assigns an MPC scheme to an operation,
    /// function argument, or function result. Its value is a `#mpc.scheme`
    /// attribute.
    constexpr const static ::llvm::StringLiteral
        kSchemeAttrName = "mpc.scheme";

    /// Name of the attribute that names the owning or receiving party on a
    /// function argument or result. Its value is a `#mpc.party` attribute.
    constexpr const static ::llvm::StringLiteral
        kPartyAttrName = "mpc.party";
  }];

  let cppNamespace = "::mlir::heir::mpc";
  let hasOperationAttrVerify = 1;
  let hasRegionArgAttrVerify = 1;
  let hasRegionResultAttrVerify = 1;
  let useDefaultAttributePrinterParser = 1;
}

#endif  // LIB_DIALECT_MPC_IR_MPCDIALECT_TD_
