#ifndef LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGDIALECT_TD_
#define LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGDIALECT_TD_

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def SecretSharing_Dialect : Dialect {
  let name = "secret_sharing";
  let summary = "Multi-party computation on secret-shared values";
  let description = [{
    The `secret_sharing` dialect describes computations on integers that are
    additively secret-shared among the parties of an MPC protocol: an N-bit
    integer is split into shares that sum to it modulo 2^N.

    One SSA value of type `!secret_sharing.additive<iN>` stands for the shared
    integer as a whole, not for one party's share of it. The ops compute on
    shared integers modulo 2^N, which matches the wrapping semantics of the
    `arith` ops on `iN`.

    Addition and subtraction are local: each party combines its own shares and
    nothing is sent. Multiplication requires the parties to interact.

    This is a minimal dialect for prototyping. It has no ops for supplying
    inputs or revealing outputs, no ops with public operands, and no
    comparison, which additive sharing does not support directly. The dialect
    does not depend on any other MPC scheme. Changing a value to or from
    another scheme's representation is done with `mpc.convert`.
  }];

  let cppNamespace = "::mlir::heir::secret_sharing";
  let useDefaultTypePrinterParser = 1;
}

#endif  // LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGDIALECT_TD_
