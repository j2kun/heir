#ifndef LIB_DIALECT_MPC_IR_MPCOPS_TD_
#define LIB_DIALECT_MPC_IR_MPCOPS_TD_

include "lib/Dialect/MPC/IR/MPCAttributes.td"
include "lib/Dialect/MPC/IR/MPCDialect.td"
include "lib/Dialect/MPC/IR/MPCTypeInterfaces.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class MPC_Op<string mnemonic, list<Trait> traits = []> :
        Op<MPC_Dialect, mnemonic, traits> {
  let cppNamespace = "::mlir::heir::mpc";
}

def MPC_ConvertOp : MPC_Op<"convert", [Pure]> {
  let summary = "Change the MPC scheme in which a secret value is represented";
  let description = [{
    `mpc.convert` takes a secret value in one MPC scheme's representation and
    produces the same secret value in another scheme's representation. The
    input and output types must both implement `MPCTypeInterface` and must
    have the same cleartext type.

    The op does not say which protocol performs the conversion. That is
    determined by the pair of types when the op is lowered.

    A conversion to the same type folds away, as does a conversion that
    undoes the conversion that produced its input.

    Example:

    ```mlir
    %wires = mpc.convert %share : !secret_sharing.additive<i32> to !garbled_circuit.wires<i32>
    ```
  }];

  let arguments = (ins MPCTypeInterface:$input);
  let results = (outs MPCTypeInterface:$output);
  let assemblyFormat = [{
    $input attr-dict `:` qualified(type($input)) `to` qualified(type($output))
  }];
  let hasFolder = 1;
  let hasVerifier = 1;
}

def MPC_ConvertSchemeOp : MPC_Op<"convert_scheme", [Pure, SameOperandsAndResultType]> {
  let summary = "Record a scheme conversion on a cleartext-typed secret value";
  let description = [{
    `mpc.convert_scheme` marks a conversion of a secret value from one MPC
    scheme to another while the program is still in cleartext (or
    `!secret.secret<T>`) form, before `--mpc-implement-kernels` materializes
    concrete scheme types and ops.

    It is inserted by `--mpc-partition` (or written by hand) to make conversion
    placement explicit in SSA form—for example, hoisted out of loops—so
    intermediate passes can inspect or transform the partitioned IR before
    lowering.

    The input and output share the same non-MPC type. When lowered by
    `--mpc-implement-kernels`, `mpc.convert_scheme` becomes `mpc.convert`
    between the concrete types of `from` and `to`.

    A conversion where `from == to`, or a round-trip `A -> B -> A`, folds away.

    Example:

    ```mlir
    %w = mpc.convert_scheme %x : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
    ```
  }];

  let arguments = (ins
    AnyType:$input,
    MPC_SchemeAttr:$from,
    MPC_SchemeAttr:$to
  );
  let results = (outs AnyType:$output);
  let assemblyFormat = [{
    $input `:` type($output) `from` qualified($from) `to` qualified($to) attr-dict
  }];
  let hasFolder = 1;
  let hasVerifier = 1;
}

def MPC_YieldOp : MPC_Op<"yield", [
    Pure, HasParent<"KernelOp">, ReturnLike, Terminator
]> {
  let summary = "Return values from an `mpc.kernel`";
  let description = [{
    `mpc.yield` terminates the body of an `mpc.kernel`. Its operand types must
    be the result types of the enclosing kernel.
  }];

  let arguments = (ins Variadic<AnyType>:$values);
  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
  let hasVerifier = 1;
}

def MPC_KernelOp : MPC_Op<"kernel", [
    HasParent<"::mlir::ModuleOp">,
    IsolatedFromAbove,
    SingleBlockImplicitTerminator<"YieldOp">,
    Symbol,
    SymbolName,
    SymbolVisibility
]> {
  let summary = "A named implementation of one operation in terms of MPC schemes";
  let description = [{
    An `mpc.kernel` describes how to implement a single operation of a
    program using the MPC scheme dialects. It has a name, typed arguments,
    result types, and a body ending in `mpc.yield`. It is defined at module
    level and its body cannot refer to values defined outside it.

    The argument and result types say in which representation the kernel
    receives each operand and produces each result. The body may use one
    scheme or several, with `mpc.convert` between them.

    ```mlir
    !additive = !secret_sharing.additive<i32>
    !wires = !garbled_circuit.wires<i32>
    !wire = !garbled_circuit.wires<i1>

    mpc.kernel @less_than(%lhs: !additive, %rhs: !additive) -> !wire {
      %0 = mpc.convert %lhs : !additive to !wires
      %1 = mpc.convert %rhs : !additive to !wires
      %2 = garbled_circuit.cmp ult, %0, %1 : !wires
      mpc.yield %2 : !wire
    }
    ```

    A user requires that a particular operation be implemented by a
    particular kernel by attaching a `#mpc.kernel` attribute to that
    operation under the name `mpc.kernel`:

    ```mlir
    %c = arith.cmpi ult, %a, %b {mpc.kernel = #mpc.kernel<@less_than>} : i32
    ```

    See the `#mpc.kernel` attribute for the conditions under which a kernel
    fits an operation. In the example, `arith.cmpi` has operands of type `i32`
    and a result of type `i1`, and the kernel takes two representations of an
    `i32` and returns a representation of an `i1`.

    Like a function, a kernel may be marked `private`, in which case it can be
    removed when no operation refers to it.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    TypeAttrOf<FunctionType>:$function_type,
    OptionalAttr<StrAttr>:$target_op
  );
  let regions = (region SizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

#endif  // LIB_DIALECT_MPC_IR_MPCOPS_TD_
