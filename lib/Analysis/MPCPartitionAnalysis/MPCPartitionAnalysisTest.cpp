#include <string>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionAnalysis.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"
#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "lib/Dialect/Secret/IR/SecretDialect.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.h"
#include "llvm/include/llvm/Support/raw_ostream.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"           // from @llvm-project
#include "mlir/include/mlir/IR/OwningOpRef.h"           // from @llvm-project
#include "mlir/include/mlir/Parser/Parser.h"            // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {
namespace mpc {
namespace {

class MPCPartitionAnalysisTest : public ::testing::Test {
 protected:
  void SetUp() override {
    context.loadDialect<arith::ArithDialect, func::FuncDialect, scf::SCFDialect,
                        secret::SecretDialect, MPCDialect,
                        secret_sharing::SecretSharingDialect,
                        garbled_circuit::GarbledCircuitDialect>();
  }

  OwningOpRef<ModuleOp> parseModule(llvm::StringRef ir) {
    return parseSourceString<ModuleOp>(ir, &context);
  }

  MLIRContext context;
};

TEST_F(MPCPartitionAnalysisTest, PolynomialSelectsSecretSharing) {
  auto module = parseModule(R"mlir(
    func.func @poly(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
      %sq = arith.muli %a, %a : i32
      %p = arith.muli %sq, %b : i32
      %r = arith.addi %p, %b : i32
      return %r : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("poly");
  ASSERT_TRUE(func);
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);

  EXPECT_EQ(analysis.getScheme(func.getArgument(0)), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(func.getArgument(1)), Scheme::kSecretSharing);
  ASSERT_EQ(part->orderedOps.size(), 3u);
  for (Operation* op : part->orderedOps) {
    EXPECT_EQ(analysis.getScheme(op), Scheme::kSecretSharing);
    EXPECT_EQ(analysis.getSelectedKernel(op), nullptr);
    EXPECT_TRUE(analysis.getConversions(op->getResult(0)).empty());
  }
}

TEST_F(MPCPartitionAnalysisTest, NearestNeighborUnpinnedMixesSchemes) {
  auto module = parseModule(R"mlir(
    func.func @nearest_neighbor(
        %qx: i32 {secret.secret}, %qy: i32 {secret.secret},
        %x0: i32 {secret.secret}, %y0: i32 {secret.secret}, %label0: i32 {secret.secret},
        %x1: i32 {secret.secret}, %y1: i32 {secret.secret}, %label1: i32 {secret.secret}) -> i32 {
      %dx0 = arith.subi %qx, %x0 : i32
      %dy0 = arith.subi %qy, %y0 : i32
      %dx0_sq = arith.muli %dx0, %dx0 : i32
      %dy0_sq = arith.muli %dy0, %dy0 : i32
      %d0 = arith.addi %dx0_sq, %dy0_sq : i32

      %dx1 = arith.subi %qx, %x1 : i32
      %dy1 = arith.subi %qy, %y1 : i32
      %dx1_sq = arith.muli %dx1, %dx1 : i32
      %dy1_sq = arith.muli %dy1, %dy1 : i32
      %d1 = arith.addi %dx1_sq, %dy1_sq : i32

      %lt = arith.cmpi ult, %d0, %d1 : i32
      %label = arith.select %lt, %label0, %label1 : i32
      return %label : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("nearest_neighbor");
  ASSERT_TRUE(func);

  // Coordinates enter in secret sharing; labels enter directly in garbled
  // circuits.
  EXPECT_EQ(analysis.getScheme(func.getArgument(0)), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(func.getArgument(4)), Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getScheme(func.getArgument(7)), Scheme::kGarbledCircuit);

  int ssOps = 0;
  int gcOps = 0;
  int convertedValues = 0;
  for (Operation& op : func.front().without_terminator()) {
    auto scheme = analysis.getScheme(&op);
    ASSERT_TRUE(scheme.has_value());
    if (isa<arith::SubIOp, arith::MulIOp, arith::AddIOp>(op)) {
      EXPECT_EQ(*scheme, Scheme::kSecretSharing);
      ++ssOps;
    } else if (isa<arith::CmpIOp, arith::SelectOp>(op)) {
      EXPECT_EQ(*scheme, Scheme::kGarbledCircuit);
      ++gcOps;
    }
    if (!analysis.getConversions(op.getResult(0)).empty()) {
      EXPECT_TRUE(isa<arith::AddIOp>(op));
      EXPECT_EQ(analysis.getConversions(op.getResult(0)).size(), 1u);
      EXPECT_EQ(analysis.getConversions(op.getResult(0))[0],
                Scheme::kGarbledCircuit);
      ++convertedValues;
    }
  }
  EXPECT_EQ(ssOps, 10);
  EXPECT_EQ(gcOps, 2);
  EXPECT_EQ(convertedValues, 2);
}

TEST_F(MPCPartitionAnalysisTest, RespectsPinnedKernelsAndAdaptsNeighbors) {
  auto module = parseModule(R"mlir(
    !additive = !secret_sharing.additive<i32>
    !wires = !garbled_circuit.wires<i32>

    mpc.kernel @mul_garbled(%lhs: !wires, %rhs: !wires) -> !wires {
      %0 = garbled_circuit.mul %lhs, %rhs : !wires
      mpc.yield %0 : !wires
    }

    func.func @pinned_mul_pulls_add(%a: i32 {secret.secret}, %b: i32 {secret.secret}, %c: i32 {secret.secret}) -> i32 {
      %p = arith.muli %a, %b {mpc.kernel = #mpc.kernel<@mul_garbled>} : i32
      %s = arith.addi %p, %c : i32
      return %s : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("pinned_mul_pulls_add");
  ASSERT_TRUE(func);
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);
  ASSERT_EQ(part->orderedOps.size(), 2u);

  // Op 0 (muli) is pinned to @mul_garbled.
  EXPECT_NE(analysis.getSelectedKernel(part->orderedOps[0]), nullptr);
  EXPECT_EQ(analysis.getSelectedKernel(part->orderedOps[0]).getSymName(),
            "mul_garbled");
  // Op 1 (addi) adapts to garbled_circuit to avoid converting %p (Y->A).
  EXPECT_EQ(analysis.getScheme(part->orderedOps[1]), Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getScheme(func.getArgument(2)), Scheme::kGarbledCircuit);
  EXPECT_TRUE(
      analysis.getConversions(part->orderedOps[0]->getResult(0)).empty());
}

TEST_F(MPCPartitionAnalysisTest, SupportsSecretGenericInput) {
  auto module = parseModule(R"mlir(
    func.func @wrapped(%a: !secret.secret<i32>, %b: !secret.secret<i32>) -> !secret.secret<i1> {
      %0 = secret.generic(%a: !secret.secret<i32>, %b: !secret.secret<i32>) {
      ^body(%x: i32, %y: i32):
        %p = arith.muli %x, %y : i32
        %c = arith.cmpi ult, %p, %x : i32
        secret.yield %c : i1
      } -> !secret.secret<i1>
      return %0 : !secret.secret<i1>
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("wrapped");
  ASSERT_TRUE(func);
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);
  ASSERT_EQ(part->orderedOps.size(), 2u);
  EXPECT_EQ(analysis.getScheme(part->orderedOps[0]), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(part->orderedOps[1]), Scheme::kGarbledCircuit);
  // Both %a (used by muli in SS and cmpi in GC) and %p need SS->GC conversion.
  EXPECT_EQ(analysis.getConversions(func.getArgument(0)).size(), 1u);
  EXPECT_EQ(analysis.getConversions(part->orderedOps[0]->getResult(0)).size(),
            1u);
}

TEST_F(MPCPartitionAnalysisTest, HighLatencyWeightShiftsDeepChainToGC) {
  auto module = parseModule(R"mlir(
    func.func @chain(%x: i32 {secret.secret}) -> i32 {
      %m1 = arith.muli %x, %x : i32
      %m2 = arith.muli %m1, %x : i32
      %m3 = arith.muli %m2, %x : i32
      %m4 = arith.muli %m3, %x : i32
      %m5 = arith.muli %m4, %x : i32
      %m6 = arith.muli %m5, %x : i32
      return %m6 : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  // Under default LAN settings, secret sharing wins.
  {
    MPCPartitionAnalysis analysis(module.get());
    ASSERT_TRUE(succeeded(analysis.solve()));
    auto func = module->lookupSymbol<func::FuncOp>("chain");
    for (Operation& op : func.front().without_terminator()) {
      EXPECT_EQ(analysis.getScheme(&op), Scheme::kSecretSharing);
    }
  }

  // Under high latency weight (WAN), garbled circuits win to avoid 6 rounds.
  {
    CostModelOptions wan;
    wan.latencyWeight = 10.0;
    wan.bandwidthWeight = 0.01;
    MPCPartitionAnalysis analysis(module.get(), wan);
    ASSERT_TRUE(succeeded(analysis.solve()));
    auto func = module->lookupSymbol<func::FuncOp>("chain");
    for (Operation& op : func.front().without_terminator()) {
      EXPECT_EQ(analysis.getScheme(&op), Scheme::kGarbledCircuit);
    }
  }
}

TEST_F(MPCPartitionAnalysisTest, SkipsPurePlaintextFunctionAndPrintsSolution) {
  auto module = parseModule(R"mlir(
    func.func @plain(%a: i32, %b: i32) -> i32 {
      %s = arith.addi %a, %b : i32
      return %s : i32
    }
    func.func @secret_add(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
      %s = arith.addi %a, %b : i32
      return %s : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  EXPECT_EQ(analysis.getPartition(module->lookupSymbol<func::FuncOp>("plain")),
            nullptr);
  EXPECT_NE(
      analysis.getPartition(module->lookupSymbol<func::FuncOp>("secret_add")),
      nullptr);

  std::string printed;
  llvm::raw_string_ostream os(printed);
  analysis.printSolution(os);
  EXPECT_NE(printed.find("@secret_add"), std::string::npos);
  EXPECT_EQ(printed.find("@plain"), std::string::npos);
}

TEST_F(MPCPartitionAnalysisTest, ScfForHoistsConversionOutsideLoop) {
  auto module = parseModule(R"mlir(
    func.func @for_loop(%x: i32 {secret.secret}, %y: i32 {secret.secret}) -> i1 {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %x) -> (i32) {
        %sq = arith.muli %acc, %acc : i32
        scf.yield %sq : i32
      }
      %lt = arith.cmpi ult, %r, %y : i32
      return %lt : i1
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("for_loop");
  ASSERT_TRUE(func);
  scf::ForOp forOp = nullptr;
  func.walk([&](scf::ForOp op) { forOp = op; });
  ASSERT_TRUE(forOp);

  // The loop iter_arg and result settle on secret sharing so the loop body has
  // zero conversions; one conversion lands on the loop result after the loop.
  EXPECT_EQ(analysis.getScheme(forOp.getRegionIterArg(0)),
            Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(forOp.getResult(0)), Scheme::kSecretSharing);
  EXPECT_TRUE(analysis.getConversions(forOp.getRegionIterArg(0)).empty());
  EXPECT_EQ(analysis.getConversions(forOp.getResult(0)).size(), 1u);
  EXPECT_EQ(analysis.getConversions(forOp.getResult(0))[0],
            Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getScheme(func.getArgument(1)), Scheme::kGarbledCircuit);
}

TEST_F(MPCPartitionAnalysisTest, ScfIfAndWhilePartitionCleanly) {
  auto module = parseModule(R"mlir(
    func.func @if_and_while(%cond: i1, %a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
      %r = scf.if %cond -> (i32) {
        %m = arith.muli %a, %a : i32
        scf.yield %m : i32
      } else {
        %lt = arith.cmpi ult, %a, %b : i32
        %sel = arith.select %lt, %a, %b : i32
        scf.yield %sel : i32
      }
      %w = scf.while (%acc = %r) : (i32) -> (i32) {
        %lt = arith.cmpi ult, %acc, %b : i32
        %sel = arith.select %lt, %acc, %b : i32
        scf.condition(%cond) %sel : i32
      } do {
      ^bb0(%arg: i32):
        scf.yield %arg : i32
      }
      return %w : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("if_and_while");
  scf::IfOp ifOp = nullptr;
  scf::WhileOp whileOp = nullptr;
  func.walk([&](scf::IfOp op) { ifOp = op; });
  func.walk([&](scf::WhileOp op) { whileOp = op; });
  ASSERT_TRUE(ifOp);
  ASSERT_TRUE(whileOp);

  // `scf.while` operates in garbled circuits, so `ifOp`'s result settles on
  // garbled circuits (avoiding conversions in the else branch and after the
  // if, converting only `%m` inside the then branch).
  EXPECT_EQ(analysis.getScheme(ifOp.getResult(0)), Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getScheme(whileOp.getResult(0)), Scheme::kGarbledCircuit);
  EXPECT_TRUE(analysis.getConversions(ifOp.getResult(0)).empty());
}

TEST_F(MPCPartitionAnalysisTest, RejectsSecretConditionOnScfIf) {
  auto module = parseModule(R"mlir(
    func.func @secret_if(%c: i1 {secret.secret}, %a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
      %r = scf.if %c -> (i32) {
        scf.yield %a : i32
      } else {
        scf.yield %b : i32
      }
      return %r : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  EXPECT_TRUE(failed(analysis.solve()));
}

TEST_F(MPCPartitionAnalysisTest, FailsOnUnsupportedUnpinnedOp) {
  auto module = parseModule(R"mlir(
    func.func @bad(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
      %q = arith.divsi %a, %b : i32
      return %q : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  EXPECT_TRUE(failed(analysis.solve()));
}

TEST_F(MPCPartitionAnalysisTest, SelectsOptimalKernelFromCandidates) {
  auto module = parseModule(R"mlir(
    !additive = !secret_sharing.additive<i32>
    !wires = !garbled_circuit.wires<i32>

    mpc.kernel @mul_ss(%lhs: !additive, %rhs: !additive) -> !additive {
      %0 = secret_sharing.mul %lhs, %rhs : !additive
      mpc.yield %0 : !additive
    }

    mpc.kernel @mul_gc(%lhs: !wires, %rhs: !wires) -> !wires {
      %0 = garbled_circuit.mul %lhs, %rhs : !wires
      mpc.yield %0 : !wires
    }

    func.func @choose_kernel(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
      %p = arith.muli %a, %b {mpc.kernel_candidates = #mpc.kernel_candidates<[@mul_ss, @mul_gc]>} : i32
      return %p : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  // Under LAN, @mul_ss is cheaper than @mul_gc.
  {
    MPCPartitionAnalysis analysis(module.get());
    ASSERT_TRUE(succeeded(analysis.solve()));
    auto func = module->lookupSymbol<func::FuncOp>("choose_kernel");
    const FunctionPartition* part = analysis.getPartition(func);
    ASSERT_NE(part, nullptr);
    ASSERT_EQ(part->orderedOps.size(), 1u);
    ASSERT_NE(analysis.getSelectedKernel(part->orderedOps[0]), nullptr);
    EXPECT_EQ(analysis.getSelectedKernel(part->orderedOps[0]).getSymName(),
              "mul_ss");
  }

  // Under extreme latency weight (WAN), @mul_gc avoids the online round.
  {
    CostModelOptions wan;
    wan.latencyWeight = 10.0;
    wan.bandwidthWeight = 0.01;
    MPCPartitionAnalysis analysis(module.get(), wan);
    ASSERT_TRUE(succeeded(analysis.solve()));
    auto func = module->lookupSymbol<func::FuncOp>("choose_kernel");
    const FunctionPartition* part = analysis.getPartition(func);
    ASSERT_NE(part, nullptr);
    ASSERT_NE(analysis.getSelectedKernel(part->orderedOps[0]), nullptr);
    EXPECT_EQ(analysis.getSelectedKernel(part->orderedOps[0]).getSymName(),
              "mul_gc");
  }
}

TEST_F(MPCPartitionAnalysisTest, DiscoversModuleLevelTargetOpKernels) {
  auto module = parseModule(R"mlir(
    !additive = !secret_sharing.additive<i32>
    !wires = !garbled_circuit.wires<i32>

    mpc.kernel @min_gc(%lhs: !wires, %rhs: !wires) -> !wires for "arith.minui" {
      %c = garbled_circuit.cmp ult, %lhs, %rhs : !wires
      %m = garbled_circuit.select %c, %lhs, %rhs : !wires
      mpc.yield %m : !wires
    }

    mpc.kernel @min_from_ss(%lhs: !additive, %rhs: !additive) -> !wires for "arith.minui" {
      %lw = mpc.convert %lhs : !additive to !wires
      %rw = mpc.convert %rhs : !additive to !wires
      %c = garbled_circuit.cmp ult, %lw, %rw : !wires
      %m = garbled_circuit.select %c, %lw, %rw : !wires
      mpc.yield %m : !wires
    }

    // %p is shared across two minui calls, so choosing @min_gc allows sharing
    // one conversion on %p instead of paying two conversions inside @min_from_ss.
    func.func @shared_min(%a: i32 {secret.secret}, %b: i32 {secret.secret},
                          %c: i32 {secret.secret}, %d: i32 {secret.secret}) -> (i32, i32) {
      %p = arith.muli %a, %b : i32
      %m0 = arith.minui %p, %c : i32
      %m1 = arith.minui %p, %d : i32
      return %m0, %m1 : i32, i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));
  auto func = module->lookupSymbol<func::FuncOp>("shared_min");
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);
  ASSERT_EQ(part->orderedOps.size(), 3u);
  EXPECT_EQ(analysis.getScheme(part->orderedOps[0]), Scheme::kSecretSharing);
  ASSERT_NE(analysis.getSelectedKernel(part->orderedOps[1]), nullptr);
  ASSERT_NE(analysis.getSelectedKernel(part->orderedOps[2]), nullptr);
  EXPECT_EQ(analysis.getSelectedKernel(part->orderedOps[1]).getSymName(),
            "min_gc");
  EXPECT_EQ(analysis.getSelectedKernel(part->orderedOps[2]).getSymName(),
            "min_gc");
  EXPECT_EQ(analysis.getConversions(part->orderedOps[0]->getResult(0)).size(),
            1u);
}

TEST_F(MPCPartitionAnalysisTest, RespectsSchemeAnnotationsAndConvertScheme) {
  auto module = parseModule(R"mlir(
    func.func @annotated(
        %a: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret},
        %b: i32 {mpc.scheme = #mpc.scheme<"secret_sharing">, secret.secret})
        -> (i32 {mpc.scheme = #mpc.scheme<"garbled_circuit">}) {
      %p = arith.muli %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
      %pw = mpc.convert_scheme %p : i32 from #mpc.scheme<"secret_sharing"> to #mpc.scheme<"garbled_circuit">
      return %pw : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));
  auto func = module->lookupSymbol<func::FuncOp>("annotated");
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);
  ASSERT_EQ(part->orderedOps.size(), 2u);
  EXPECT_EQ(analysis.getScheme(part->orderedOps[0]), Scheme::kSecretSharing);
  EXPECT_TRUE(
      analysis.getConversions(part->orderedOps[0]->getResult(0)).empty());
  EXPECT_TRUE(
      analysis.getConversions(part->orderedOps[1]->getResult(0)).empty());
}

}  // namespace
}  // namespace mpc
}  // namespace heir
}  // namespace mlir
