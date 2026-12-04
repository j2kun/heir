#ifndef LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITOPS_TD_
#define LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITOPS_TD_

include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.td"
include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class GarbledCircuit_Op<string mnemonic, list<Trait> traits = []> :
        Op<GarbledCircuit_Dialect, mnemonic, traits> {
  let cppNamespace = "::mlir::heir::garbled_circuit";
}

def GarbledCircuit_WiresOrTensor : AnyTypeOf<[
    GarbledCircuit_Wires,
    RankedTensorOf<[GarbledCircuit_Wires]>
]>;

class GarbledCircuit_BinaryOp<string mnemonic, list<Trait> traits = []> :
        GarbledCircuit_Op<mnemonic, traits # [Pure, SameOperandsAndResultType]> {
  let arguments = (ins GarbledCircuit_WiresOrTensor:$lhs, GarbledCircuit_WiresOrTensor:$rhs);
  let results = (outs GarbledCircuit_WiresOrTensor:$output);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($output))";
}

def GarbledCircuit_AddOp : GarbledCircuit_BinaryOp<"add", [Commutative]> {
  let summary = "Add two garbled integers";
  let description = [{
    Computes the sum of two garbled N-bit integers modulo 2^N with an adder
    circuit.
  }];
}

def GarbledCircuit_SubOp : GarbledCircuit_BinaryOp<"sub"> {
  let summary = "Subtract two garbled integers";
  let description = [{
    Computes the difference of two garbled N-bit integers modulo 2^N with a
    subtractor circuit.
  }];
}

def GarbledCircuit_MulOp : GarbledCircuit_BinaryOp<"mul", [Commutative]> {
  let summary = "Multiply two garbled integers";
  let description = [{
    Computes the product of two garbled N-bit integers modulo 2^N with a
    multiplier circuit.
  }];
}

// The type of a single garbled bit, in the context of the type `$_self`.
class GarbledCircuit_BitTypeOf<string summary, string from, string to> :
        TypesMatchWith<summary, from, to,
            "::mlir::heir::garbled_circuit::getGarbledBitType($_self)">;

def GarbledCircuit_CmpOp : GarbledCircuit_Op<"cmp", [
    Pure,
    SameTypeOperands,
    GarbledCircuit_BitTypeOf<"output is a single garbled bit", "lhs", "output">
]> {
  let summary = "Compare two garbled integers";
  let description = [{
    Compares two garbled N-bit integers with a comparator circuit. The
    predicate has the same meaning as for `arith.cmpi`, and the result is a
    single garbled bit of type `!garbled_circuit.wires<i1>`.

    Example:

    ```mlir
    %bit = garbled_circuit.cmp ult, %a, %b : !garbled_circuit.wires<i32>
    ```
  }];

  let arguments = (ins
    Arith_CmpIPredicateAttr:$predicate,
    GarbledCircuit_WiresOrTensor:$lhs,
    GarbledCircuit_WiresOrTensor:$rhs
  );
  let results = (outs GarbledCircuit_WiresOrTensor:$output);
  let assemblyFormat = [{
    $predicate `,` $lhs `,` $rhs attr-dict `:` qualified(type($lhs))
  }];
}

def GarbledCircuit_SelectOp : GarbledCircuit_Op<"select", [
    Pure,
    AllTypesMatch<["trueValue", "falseValue", "output"]>,
    GarbledCircuit_BitTypeOf<"condition is a single garbled bit (or matching tensor of garbled bits)", "output",
                             "condition">
]> {
  let summary = "Choose between two garbled integers (or tensors thereof)";
  let description = [{
    Returns `trueValue` if the garbled bit `condition` is 1 and `falseValue`
    otherwise, with a multiplexer circuit.

    Example:

    ```mlir
    %min = garbled_circuit.select %bit, %a, %b : !garbled_circuit.wires<i32>
    ```
  }];

  let arguments = (ins
    GarbledCircuit_WiresOrTensor:$condition,
    GarbledCircuit_WiresOrTensor:$trueValue,
    GarbledCircuit_WiresOrTensor:$falseValue
  );
  let results = (outs GarbledCircuit_WiresOrTensor:$output);
  let assemblyFormat = [{
    $condition `,` $trueValue `,` $falseValue attr-dict `:` qualified(type($output))
  }];
}

def GarbledCircuit_ShrSIOp : GarbledCircuit_Op<"shrsi", [
    Pure,
    AllTypesMatch<["input", "output"]>
]> {
  let summary = "Arithmetic right-shift of a garbled integer (or tensor) by a constant";
  let description = [{
    Performs a signed (arithmetic) right shift of a garbled N-bit integer (or
    ranked tensor of garbled integers) by a compile-time constant `shift`
    (`0 <= shift < N`). In a garbled circuit, shifting by a public constant is
    pure wire re-indexing and sign-wire duplication (zero non-free AND gates),
    making it ideal for exact fixed-point truncation and power-of-two division.

    Example:

    ```mlir
    %trunc = garbled_circuit.shrsi %x, 12 : !garbled_circuit.wires<i32>
    ```
  }];

  let arguments = (ins
    GarbledCircuit_WiresOrTensor:$input,
    I64Attr:$shift
  );
  let results = (outs GarbledCircuit_WiresOrTensor:$output);
  let assemblyFormat = [{
    $input `,` $shift attr-dict `:` qualified(type($output))
  }];
  let hasVerifier = 1;
}

#endif  // LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITOPS_TD_
