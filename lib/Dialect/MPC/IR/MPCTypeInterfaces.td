#ifndef LIB_DIALECT_MPC_IR_MPCTYPEINTERFACES_TD_
#define LIB_DIALECT_MPC_IR_MPCTYPEINTERFACES_TD_

include "mlir/IR/OpBase.td"

def MPCTypeInterface : TypeInterface<"MPCTypeInterface"> {
  let cppNamespace = "::mlir::heir::mpc";
  let description = [{
    This interface marks a type as the representation of a secret value in one
    particular MPC scheme, such as an additive secret sharing or a bundle of
    garbled-circuit wires.

    Each MPC scheme dialect defines its own types and has them implement this
    interface. The scheme-agnostic parts of the `mpc` dialect (`mpc.convert`,
    `mpc.kernel`, and the `mpc.kernel` attribute) are defined only in terms of
    this interface, so that the scheme dialects do not depend on one another.
  }];

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Returns the type of the cleartext value this type represents, e.g.,
        `i32` for an additive secret sharing of a 32-bit integer.
      }],
      /*retTy=*/"::mlir::Type",
      /*methodName=*/"getCleartextType",
      /*args=*/(ins)
    >,
  ];
}

#endif  // LIB_DIALECT_MPC_IR_MPCTYPEINTERFACES_TD_
