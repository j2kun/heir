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

def MPC_KernelCandidatesAttr : MPC_Attr<"KernelCandidates", "kernel_candidates", [
    DeclareAttrInterfaceMethods<SymbolUserAttrInterface>
]> {
  let summary = "Lists candidate `mpc.kernel` implementations for an operation";
  let description = [{
    This attribute is attached to an operation, under the name
    `mpc.kernel_candidates`, to give the partitioning solver a set of competing
    `mpc.kernel` implementations to choose from.

    ```mlir
    %m = arith.minui %a, %b {
      mpc.kernel_candidates = #mpc.kernel_candidates<[@min_gc, @min_ss]>
    } : i32
    ```

    The list must be non-empty and contain distinct kernel names. The verifier
    checks that every named kernel exists in the enclosing module and fits the
    operation, under the same signature rules as `#mpc.kernel`.
  }];

  let parameters = (ins
    ArrayRefParameter<"::mlir::FlatSymbolRefAttr", "candidate kernels">:$kernels
  );
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def MPC_SchemeAttr : MPC_Attr<"Scheme", "scheme"> {
  let summary = "Names an MPC scheme assigned to a value or operation";
  let description = [{
    This attribute names an MPC scheme (for example `"secret_sharing"` or
    `"garbled_circuit"`) in a scheme-agnostic way.

    Under the name `mpc.scheme`, it may be attached to:

    - an operation, to constrain or record the scheme chosen for it;
    - a `func.func` argument or result, to constrain or record the scheme of
      that boundary value.

    It is also used as the source and destination attributes of
    `mpc.convert_scheme`.

    ```mlir
    %s = arith.addi %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
    ```
  }];

  let parameters = (ins StringRefParameter<"MPC scheme name">:$scheme);
  let assemblyFormat = "`<` $scheme `>`";
  let genVerifyDecl = 1;
}

def MPC_PartyAttr : MPC_Attr<"Party", "party"> {
  let summary = "Names an MPC party (or \"all\") for input ownership or output reveal";
  let description = [{
    This attribute names a participating party in an MPC protocol (for example
    `"server"`, `"client"`, `"alice"`, `"bob"`) or `"all"` (for outputs
    revealed to every party).

    Under the name `mpc.party`, it may be attached to:

    - a `func.func` argument, to identify which party supplies that private
      input (must not be `"all"`);
    - a `func.func` result, to identify which party (or `"all"`) learns that
      output.

    It is also used by `mpc.input` and `mpc.reveal`.

    ```mlir
    func.func @f(%a: i32 {secret.secret, mpc.party = #mpc.party<"server">})
        -> (i32 {mpc.party = #mpc.party<"all">})
    ```
  }];

  let parameters = (ins StringRefParameter<"MPC party name">:$party);
  let assemblyFormat = "`<` $party `>`";
  let genVerifyDecl = 1;
}

#endif  // LIB_DIALECT_MPC_IR_MPCATTRIBUTES_TD_
