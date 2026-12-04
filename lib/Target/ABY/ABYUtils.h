#ifndef LIB_TARGET_ABY_ABYUTILS_H_
#define LIB_TARGET_ABY_ABYUTILS_H_

#include <optional>
#include <string>

#include "lib/Analysis/SelectVariableNames/SelectVariableNames.h"
#include "llvm/include/llvm/ADT/StringRef.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/Support/IndentedOstream.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace aby {

/// Configuration options for the ABY C++ and header emitters.
struct ABYOptions {
  std::string serverParty = "server";
  std::string clientParty = "client";
};

/// How an MLIR `func.func` maps to an ABY C++ function signature.
enum class FunctionMode {
  /// Full 2PC entry point using `mpc.input` / `mpc.reveal` and cleartext
  /// arguments/results. Takes `(ABYParty* party, e_role role, ...)`, builds
  /// the circuit, executes `party->ExecCircuit()`, and returns cleartext.
  EntryPoint,
  /// Circuit-building subfunction taking/returning `share*` values (or using
  /// MPC ops without `mpc.input`/`mpc.reveal`). Takes
  /// `(ArithmeticCircuit* ac, BooleanCircuit* yc, BooleanCircuit* bc, ...)`.
  CircuitOnly,
  /// Pure plaintext helper function with no MPC types or ops.
  Plaintext,
};

/// Validates `ABYOptions` (non-empty, distinct party names, neither "all").
LogicalResult validateABYOptions(const ABYOptions& options, Location loc);

/// Emits standard C++ and ABY `#include` directives.
void emitABYIncludes(raw_indented_ostream& os, bool isHeader);

/// Maps an MLIR type to its C++ type name for ABY codegen (`share*`, `bool`,
/// `uint8_t`, `uint16_t`, `uint32_t`, `uint64_t`, `int64_t`).
FailureOr<std::string> convertType(Type type, Location loc);

/// Maps a signless integer type of width 8/16/32/64 to its signed C++ type
/// (`int8_t`, `int16_t`, `int32_t`, `int64_t`).
FailureOr<std::string> convertSignedIntType(IntegerType intType, Location loc);

/// Maps the function result list to a C++ return type (`void`, `T`, or
/// `std::tuple<T0, T1, ...>`).
FailureOr<std::string> convertReturnType(TypeRange resultTypes, Location loc);

/// Classifies `funcOp` into `EntryPoint`, `CircuitOnly`, or `Plaintext`,
/// diagnosing mixed `mpc.input`/`mpc.reveal` + `MPCTypeInterface` signatures.
FailureOr<FunctionMode> classifyFunction(func::FuncOp funcOp);

/// Verifies that all `!secret_sharing.additive<iN>` types appearing in
/// `funcOp` use a single ABY-supported bitwidth in `{8, 16, 32, 64}` (ABY's
/// `ArithSharing<T>` supports one bitwidth per `ABYParty`).
/// Returns `std::nullopt` if `funcOp` does not use arithmetic sharing.
FailureOr<std::optional<unsigned>> checkFunctionArithBitlen(
    func::FuncOp funcOp);

/// Resolves a party name to an ABY `e_role` enumerator (`SERVER`, `CLIENT`,
/// or `ALL` when `allowAll` is true).
FailureOr<std::string> resolvePartyRole(StringRef partyName,
                                        const ABYOptions& options, Location loc,
                                        bool allowAll);

/// Emits `<retType> <funcName>(<params...>)` (without trailing `;` or `{`).
LogicalResult emitFunctionSignature(raw_indented_ostream& os,
                                    func::FuncOp funcOp, FunctionMode mode,
                                    const SelectVariableNames& variableNames);

}  // namespace aby
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_ABY_ABYUTILS_H_
