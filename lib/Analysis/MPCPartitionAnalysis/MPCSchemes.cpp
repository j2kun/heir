#include "lib/Analysis/MPCPartitionAnalysis/MPCSchemes.h"

#include <optional>

#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
#include "lib/Dialect/MPC/IR/MPCAttributes.h"
#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "lib/Dialect/Secret/IR/SecretTypes.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingTypes.h"
#include "llvm/include/llvm/ADT/StringRef.h"          // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"        // from @llvm-project
#include "llvm/include/llvm/Support/ErrorHandling.h"  // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"               // from @llvm-project

namespace mlir {
namespace heir {
namespace mpc {

llvm::StringRef schemeName(Scheme scheme) {
  switch (scheme) {
    case Scheme::kSecretSharing:
      return "secret_sharing";
    case Scheme::kGarbledCircuit:
      return "garbled_circuit";
  }
  llvm_unreachable("unknown MPC scheme");
}

std::optional<Scheme> parseSchemeName(llvm::StringRef name) {
  if (name == "secret_sharing") return Scheme::kSecretSharing;
  if (name == "garbled_circuit") return Scheme::kGarbledCircuit;
  return std::nullopt;
}

SchemeAttr getSchemeAttr(MLIRContext* ctx, Scheme scheme) {
  return SchemeAttr::get(ctx, schemeName(scheme));
}

std::optional<Scheme> parseSchemeAttr(SchemeAttr attr) {
  if (!attr) return std::nullopt;
  return parseSchemeName(attr.getScheme());
}

std::optional<Scheme> getSchemeForType(Type type) {
  if (isa<secret_sharing::AdditiveType>(type)) return Scheme::kSecretSharing;
  if (isa<garbled_circuit::WiresType>(type)) return Scheme::kGarbledCircuit;
  return std::nullopt;
}

Type getTypeForScheme(Type cleartextType, Scheme scheme) {
  MLIRContext* ctx = cleartextType.getContext();
  switch (scheme) {
    case Scheme::kSecretSharing:
      return secret_sharing::AdditiveType::get(ctx, cleartextType);
    case Scheme::kGarbledCircuit:
      return garbled_circuit::WiresType::get(ctx, cleartextType);
  }
  llvm_unreachable("unknown MPC scheme");
}

Type unwrapCleartextType(Type type) {
  if (auto secretTy = dyn_cast<secret::SecretType>(type)) {
    return secretTy.getValueType();
  }
  if (auto mpcTy = dyn_cast<MPCTypeInterface>(type)) {
    return mpcTy.getCleartextType();
  }
  return type;
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
