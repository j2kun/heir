#ifndef LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITTYPES_TD_
#define LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITTYPES_TD_

include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.td"
include "lib/Dialect/HEIRInterfaces.td"
include "lib/Dialect/MPC/IR/MPCTypeInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/OpAsmInterface.td"

// A base class for all types in this dialect
class GarbledCircuit_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<GarbledCircuit_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def GarbledCircuit_Wires : GarbledCircuit_Type<"Wires", "wires", [
    MPCTypeInterface,
    OpAsmTypeInterface,
    SecretTypeInterface
]> {
  let summary = "integer carried on garbled wires";
  let description = [{
    A value of type `!garbled_circuit.wires<iN>` is an N-bit integer carried
    on N wires of a garbled circuit. The parameter is the cleartext type,
    which must be a signless integer type. A single garbled bit, such as the
    result of a comparison, has type `!garbled_circuit.wires<i1>`.

    Example:

    ```mlir
    !garbled_circuit.wires<i32>
    ```
  }];

  let parameters = (ins "::mlir::Type":$cleartextType);
  let assemblyFormat = "`<` $cleartextType `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    // OpAsmTypeInterface methods.
    ::mlir::OpAsmDialectInterface::AliasResult getAlias(::llvm::raw_ostream &os) const {
      os << "wires_" << getCleartextType();
      return ::mlir::OpAsmDialectInterface::AliasResult::FinalAlias;
    }
  }];
}

#endif  // LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITTYPES_TD_
