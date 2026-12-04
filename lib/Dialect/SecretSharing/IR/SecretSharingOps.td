#ifndef LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGOPS_TD_
#define LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGOPS_TD_

include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.td"
include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class SecretSharing_Op<string mnemonic, list<Trait> traits = []> :
        Op<SecretSharing_Dialect, mnemonic, traits> {
  let cppNamespace = "::mlir::heir::secret_sharing";
}

def SecretSharing_AdditiveOrTensor : AnyTypeOf<[
    SecretSharing_Additive,
    RankedTensorOf<[SecretSharing_Additive]>
]>;

class SecretSharing_BinaryOp<string mnemonic, list<Trait> traits = []> :
        SecretSharing_Op<mnemonic, traits # [Pure, SameOperandsAndResultType]> {
  let arguments = (ins SecretSharing_AdditiveOrTensor:$lhs, SecretSharing_AdditiveOrTensor:$rhs);
  let results = (outs SecretSharing_AdditiveOrTensor:$output);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($output))";
}

def SecretSharing_AddOp : SecretSharing_BinaryOp<"add", [Commutative]> {
  let summary = "Add two secret-shared integers";
  let description = [{
    Computes the sum of two shared integers modulo 2^N. This is a local
    operation: each party adds its own shares.
  }];
}

def SecretSharing_SubOp : SecretSharing_BinaryOp<"sub"> {
  let summary = "Subtract two secret-shared integers";
  let description = [{
    Computes the difference of two shared integers modulo 2^N. This is a local
    operation: each party subtracts its own shares.
  }];
}

def SecretSharing_MulOp : SecretSharing_BinaryOp<"mul", [Commutative]> {
  let summary = "Multiply two secret-shared integers";
  let description = [{
    Computes the product of two shared integers modulo 2^N. Unlike addition
    and subtraction, this requires the parties to interact.
  }];
}

#endif  // LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGOPS_TD_
