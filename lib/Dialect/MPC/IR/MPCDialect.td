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
    /// Name of the attribute that pins an operation to the `mpc.kernel` that
    /// must implement it. Its value is a `#mpc.kernel` attribute.
    constexpr const static ::llvm::StringLiteral
        kKernelAttrName = "mpc.kernel";
  }];

  let cppNamespace = "::mlir::heir::mpc";
  let hasOperationAttrVerify = 1;
  let useDefaultAttributePrinterParser = 1;
}

#endif  // LIB_DIALECT_MPC_IR_MPCDIALECT_TD_
