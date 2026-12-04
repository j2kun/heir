#ifndef LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCSCHEMES_H_
#define LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCSCHEMES_H_

#include <optional>

#include "lib/Dialect/MPC/IR/MPCAttributes.h"
#include "llvm/include/llvm/ADT/StringRef.h"   // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"        // from @llvm-project

namespace mlir {
namespace heir {
namespace mpc {

enum class Scheme : int {
  kSecretSharing = 0,
  kGarbledCircuit = 1,
};

constexpr int kNumSchemes = 2;

// Returns the canonical `#mpc.scheme<"...">` name for `scheme`.
llvm::StringRef schemeName(Scheme scheme);

// Parses a `#mpc.scheme<"...">` name back to a `Scheme`, or returns nullopt if
// unknown.
std::optional<Scheme> parseSchemeName(llvm::StringRef name);

// Constructs the `#mpc.scheme<"...">` attribute for `scheme`.
SchemeAttr getSchemeAttr(MLIRContext* ctx, Scheme scheme);

// Parses a `#mpc.scheme<"...">` attribute to a `Scheme`, or returns nullopt if
// null or unknown.
std::optional<Scheme> parseSchemeAttr(SchemeAttr attr);

// Returns true if `type` is an MPC type (`MPCTypeInterface`) or a
// `RankedTensorType` whose element type implements `MPCTypeInterface`.
bool isMPCType(Type type);

// Maps an MPC scheme type (`!secret_sharing.additive<...>`,
// `!garbled_circuit.wires<...>`, or a `RankedTensorType` thereof) to its
// Scheme, or nullopt for other types.
std::optional<Scheme> getSchemeForType(Type type);

// Constructs the MPC representation type for `cleartextType` in `scheme`.
// If `cleartextType` is a `RankedTensorType`, returns a `RankedTensorType` with
// the same shape and the MPC-wrapped element type.
Type getTypeForScheme(Type cleartextType, Scheme scheme);

// Unwraps `!secret.secret<T>`, `MPCTypeInterface`, or a `RankedTensorType` of
// `MPCTypeInterface` to the underlying cleartext type `T` (returning `type`
// unchanged otherwise).
Type unwrapCleartextType(Type type);

}  // namespace mpc
}  // namespace heir
}  // namespace mlir

#endif  // LIB_ANALYSIS_MPCPARTITIONANALYSIS_MPCSCHEMES_H_
