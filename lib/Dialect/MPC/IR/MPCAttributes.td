#ifndef LIB_DIALECT_MPC_IR_MPCATTRIBUTES_TD_
#define LIB_DIALECT_MPC_IR_MPCATTRIBUTES_TD_

include "lib/Dialect/MPC/IR/MPCDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/SymbolInterfaces.td"

class MPC_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<MPC_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

def MPC_KernelAttr : MPC_Attr<"Kernel", "kernel", [
    DeclareAttrInterfaceMethods<SymbolUserAttrInterface>
]> {
  let summary = "Requires an operation to be implemented by a given `mpc.kernel`";
  let description = [{
    This attribute is attached to an operation, under the name `mpc.kernel`,
    to require that the operation be implemented by a particular `mpc.kernel`.
    It is how a user overrides the compiler's choice of MPC scheme for a
    single operation.

    ```mlir
    %c = arith.cmpi ult, %a, %b {mpc.kernel = #mpc.kernel<@less_than>} : i32
    ```

    The verifier checks that the kernel exists in the enclosing module and
    that it fits the operation. The kernel must have one argument per operand
    and one result per result of the operation, and each of its types must
    either equal the corresponding type on the operation, or implement
    `MPCTypeInterface` with that type as its cleartext type.

    The verifier does not check that the kernel computes the same function as
    the operation.

    The attribute is discardable. A pass that replaces a pinned operation
    does not carry the pin over to the replacement, so kernels must be
    applied before any such pass runs. For example, canonicalization rewrites
    an `arith.cmpi` followed by an `arith.select` between its two operands
    into a single `arith.minui`, and pins on the two original operations are
    lost.
  }];

  let parameters = (ins "::mlir::FlatSymbolRefAttr":$kernel);
  let assemblyFormat = "`<` $kernel `>`";
}

#endif  // LIB_DIALECT_MPC_IR_MPCATTRIBUTES_TD_
