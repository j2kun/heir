#include "lib/Dialect/MPC/IR/MPCOps.h"

#include <optional>

#include "lib/Dialect/MPC/IR/MPCTypeInterfaces.h"
#include "llvm/include/llvm/ADT/STLExtras.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"        // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVectorExtras.h"  // from @llvm-project
#include "llvm/include/llvm/Support/Casting.h"        // from @llvm-project
#include "mlir/include/mlir/IR/Block.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"   // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"        // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"        // from @llvm-project
#include "mlir/include/mlir/IR/OpImplementation.h"    // from @llvm-project
#include "mlir/include/mlir/IR/OperationSupport.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Region.h"              // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"               // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace mpc {

//===----------------------------------------------------------------------===//
// ConvertOp
//===----------------------------------------------------------------------===//

LogicalResult ConvertOp::verify() {
  auto inputType = cast<MPCTypeInterface>(getInput().getType());
  auto outputType = cast<MPCTypeInterface>(getOutput().getType());
  if (inputType.getCleartextType() != outputType.getCleartextType()) {
    return emitOpError()
           << "requires input and output to represent the same cleartext "
              "type, but "
           << getInput().getType() << " represents "
           << inputType.getCleartextType() << " and " << getOutput().getType()
           << " represents " << outputType.getCleartextType();
  }
  return success();
}

OpFoldResult ConvertOp::fold(FoldAdaptor adaptor) {
  // A conversion to the same representation is a no-op.
  if (getInput().getType() == getOutput().getType()) return getInput();

  // A conversion that undoes the conversion producing its input is a no-op.
  if (auto producer = getInput().getDefiningOp<ConvertOp>()) {
    if (producer.getInput().getType() == getOutput().getType())
      return producer.getInput();
  }

  return {};
}

//===----------------------------------------------------------------------===//
// ConvertSchemeOp
//===----------------------------------------------------------------------===//

LogicalResult ConvertSchemeOp::verify() {
  if (isa<MPCTypeInterface>(getInput().getType())) {
    return emitOpError() << "operates on non-MPC types, but got "
                         << getInput().getType()
                         << " (use 'mpc.convert' for concrete MPC types)";
  }
  return success();
}

OpFoldResult ConvertSchemeOp::fold(FoldAdaptor adaptor) {
  // A conversion to the same scheme is a no-op.
  if (getFrom() == getTo()) return getInput();

  // A conversion that undoes the conversion producing its input is a no-op.
  if (auto producer = getInput().getDefiningOp<ConvertSchemeOp>()) {
    if (producer.getTo() == getFrom() && producer.getFrom() == getTo()) {
      return producer.getInput();
    }
  }

  return {};
}

//===----------------------------------------------------------------------===//
// YieldOp
//===----------------------------------------------------------------------===//

LogicalResult YieldOp::verify() {
  // The HasParent trait ensures the parent is a KernelOp, and the parent's
  // attributes are verified before the ops in its body.
  auto kernel = cast<KernelOp>((*this)->getParentOp());
  ArrayRef<Type> resultTypes = kernel.getFunctionType().getResults();
  if (!llvm::equal(getOperandTypes(), resultTypes)) {
    return emitOpError() << "yields values of types (" << getOperandTypes()
                         << "), but the enclosing kernel '@"
                         << kernel.getSymName() << "' returns (" << resultTypes
                         << ")";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// KernelOp
//===----------------------------------------------------------------------===//

LogicalResult KernelOp::verify() {
  ArrayRef<Type> argumentTypes = getFunctionType().getInputs();
  Block& body = getBody().front();
  if (!llvm::equal(body.getArgumentTypes(), argumentTypes)) {
    return emitOpError() << "has block arguments of types ("
                         << body.getArgumentTypes()
                         << "), but its type declares arguments of types ("
                         << argumentTypes << ")";
  }
  if (std::optional<StringRef> targetOp = getTargetOp()) {
    if (targetOp->empty()) {
      return emitOpError() << "target_op must not be empty";
    }
  }
  return success();
}

// Parses
//
//   mpc.kernel private @name(%arg0: type0, ...) -> (resultType0, ...)
//       for "op.name" attributes {...} { body }
//
// where the visibility keyword, the result list, the `for` clause, and the
// attribute dictionary are optional.
ParseResult KernelOp::parse(OpAsmParser& parser, OperationState& result) {
  (void)impl::parseOptionalVisibilityKeyword(parser, result.attributes);

  StringAttr nameAttr;
  if (parser.parseSymbolName(nameAttr,
                             getSymNameAttrName(result.name).getValue(),
                             result.attributes))
    return failure();

  SmallVector<OpAsmParser::Argument> arguments;
  if (parser.parseArgumentList(arguments, OpAsmParser::Delimiter::Paren,
                               /*allowType=*/true))
    return failure();

  SmallVector<Type> resultTypes;
  if (parser.parseOptionalArrowTypeList(resultTypes)) return failure();

  SmallVector<Type> argumentTypes = llvm::map_to_vector(
      arguments, [](const OpAsmParser::Argument& arg) { return arg.type; });
  result.addAttribute(getFunctionTypeAttrName(result.name),
                      TypeAttr::get(parser.getBuilder().getFunctionType(
                          argumentTypes, resultTypes)));

  if (succeeded(parser.parseOptionalKeyword("for"))) {
    StringAttr targetOpAttr;
    if (parser.parseAttribute(targetOpAttr,
                              getTargetOpAttrName(result.name).getValue(),
                              result.attributes))
      return failure();
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  Region* body = result.addRegion();
  if (parser.parseRegion(*body, arguments, /*enableNameShadowing=*/true))
    return failure();
  KernelOp::ensureTerminator(*body, parser.getBuilder(), result.location);
  return success();
}

void KernelOp::print(OpAsmPrinter& p) {
  p << ' ';
  if (StringAttr visibility = getSymVisibilityAttr())
    p << visibility.getValue() << ' ';
  p.printSymbolName(getSymName());

  p << '(';
  llvm::interleaveComma(getBody().getArguments(), p,
                        [&](BlockArgument arg) { p.printRegionArgument(arg); });
  p << ')';
  p.printOptionalArrowTypeList(getFunctionType().getResults());

  if (StringAttr targetOp = getTargetOpAttr()) {
    p << " for ";
    p.printAttribute(targetOp);
  }

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getSymNameAttrName().getValue(), getSymVisibilityAttrName().getValue(),
       getFunctionTypeAttrName().getValue(), getTargetOpAttrName().getValue()});

  p << ' ';
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/true);
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
