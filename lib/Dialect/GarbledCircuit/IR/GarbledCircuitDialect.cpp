#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"

#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"   // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/DialectImplementation.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project

// NOLINTBEGIN(misc-include-cleaner): Required to define GarbledCircuitDialect,
// GarbledCircuitTypes, and GarbledCircuitOps
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.h"
// NOLINTEND(misc-include-cleaner)

// Generated definitions
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.cpp.inc"

#define GET_OP_CLASSES
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.cpp.inc"

namespace mlir {
namespace heir {
namespace garbled_circuit {

void GarbledCircuitDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitOps.cpp.inc"
      >();
}

LogicalResult WiresType::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError, Type cleartextType) {
  auto integerType = dyn_cast<IntegerType>(cleartextType);
  if (!integerType || !integerType.isSignless()) {
    return emitError() << "expected the cleartext type of garbled wires to be "
                          "a signless integer type, but found "
                       << cleartextType;
  }
  return success();
}

Type getGarbledBitType(Type type) {
  MLIRContext* context = type.getContext();
  return WiresType::get(context, IntegerType::get(context, 1));
}

}  // namespace garbled_circuit
}  // namespace heir
}  // namespace mlir
