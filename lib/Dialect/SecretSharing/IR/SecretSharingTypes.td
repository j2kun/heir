#ifndef LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGTYPES_TD_
#define LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGTYPES_TD_

include "lib/Dialect/HEIRInterfaces.td"
include "lib/Dialect/MPC/IR/MPCTypeInterfaces.td"
include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/OpAsmInterface.td"

// A base class for all types in this dialect
class SecretSharing_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<SecretSharing_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def SecretSharing_Additive : SecretSharing_Type<"Additive", "additive", [
    MPCTypeInterface,
    OpAsmTypeInterface,
    SecretTypeInterface
]> {
  let summary = "additively secret-shared integer";
  let description = [{
    A value of type `!secret_sharing.additive<iN>` is an N-bit integer split
    among the parties into shares that sum to it modulo 2^N. The parameter is
    the cleartext type, which must be a signless integer type.

    Example:

    ```mlir
    !secret_sharing.additive<i32>
    ```
  }];

  let parameters = (ins "::mlir::Type":$cleartextType);
  let assemblyFormat = "`<` $cleartextType `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    // OpAsmTypeInterface methods.
    ::mlir::OpAsmDialectInterface::AliasResult getAlias(::llvm::raw_ostream &os) const {
      os << "additive_" << getCleartextType();
      return ::mlir::OpAsmDialectInterface::AliasResult::FinalAlias;
    }
  }];
}

#endif  // LIB_DIALECT_SECRETSHARING_IR_SECRETSHARINGTYPES_TD_
