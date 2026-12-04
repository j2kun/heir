#ifndef LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITDIALECT_TD_
#define LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITDIALECT_TD_

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def GarbledCircuit_Dialect : Dialect {
  let name = "garbled_circuit";
  let summary = "Multi-party computation with garbled circuits";
  let description = [{
    The `garbled_circuit` dialect describes computations evaluated as a
    garbled boolean circuit. A value of type `!garbled_circuit.wires<iN>` is
    an N-bit integer carried on N garbled wires.

    The ops are word-level: each stands for the boolean circuit that computes
    it. This is the granularity at which a program is partitioned among MPC
    schemes, and at which MPC libraries expose garbled integers. With free-XOR
    garbling, the cost of an op is proportional to the number of AND gates in
    its circuit: on the order of N for addition, subtraction, comparison and
    selection, and on the order of N^2 for multiplication.

    This is a minimal dialect for prototyping. It has no ops for supplying
    inputs or revealing outputs, no ops with public operands, no bit-level
    gates, and it does not record which party garbles and which evaluates.
    The dialect does not depend on any other MPC scheme. Changing a value to
    or from another scheme's representation is done with `mpc.convert`.
  }];

  let cppNamespace = "::mlir::heir::garbled_circuit";
  let useDefaultTypePrinterParser = 1;
}

#endif  // LIB_DIALECT_GARBLEDCIRCUIT_IR_GARBLEDCIRCUITDIALECT_TD_
