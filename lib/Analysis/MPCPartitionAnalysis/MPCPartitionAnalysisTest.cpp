#include <string>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionAnalysis.h"
#include "lib/Dialect/GarbledCircuit/IR/GarbledCircuitDialect.h"
#include "lib/Dialect/MPC/IR/MPCDialect.h"
#include "lib/Dialect/Secret/IR/SecretDialect.h"
#include "lib/Dialect/SecretSharing/IR/SecretSharingDialect.h"
#include "llvm/include/llvm/Support/raw_ostream.h"       // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"        // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/OwningOpRef.h"            // from @llvm-project
#include "mlir/include/mlir/Parser/Parser.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project

namespace mlir {
namespace heir {
namespace mpc {
namespace {

class MPCPartitionAnalysisTest : public ::testing::Test {
 protected:
  void SetUp() override {
    context.loadDialect<arith::ArithDialect, func::FuncDialect,
                        linalg::LinalgDialect, scf::SCFDialect,
                        tensor::TensorDialect, secret::SecretDialect,
                        MPCDialect, secret_sharing::SecretSharingDialect,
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

  // Under WAN round latency (20 ms RTT), garbled circuits win to avoid 6
  // sequential online rounds.
  {
    CostModelOptions wan;
    wan.roundLatency = 20000.0;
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

  // Under WAN round latency (20 ms RTT), @mul_gc avoids the online round.
  {
    CostModelOptions wan;
    wan.roundLatency = 20000.0;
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

    mpc.kernel @div_gc(%lhs: !wires, %rhs: !wires) -> !wires for "arith.divui" {
      %c = garbled_circuit.cmp ult, %lhs, %rhs : !wires
      %m = garbled_circuit.select %c, %lhs, %rhs : !wires
      mpc.yield %m : !wires
    }

    mpc.kernel @div_from_ss(%lhs: !additive, %rhs: !additive) -> !wires for "arith.divui" {
      %lw = mpc.convert %lhs : !additive to !wires
      %rw = mpc.convert %rhs : !additive to !wires
      %c = garbled_circuit.cmp ult, %lw, %rw : !wires
      %m = garbled_circuit.select %c, %lw, %rw : !wires
      mpc.yield %m : !wires
    }

    // %p is shared across two divui calls, so choosing @div_gc allows sharing
    // one conversion on %p instead of paying two conversions inside
    // @div_from_ss.
    func.func @shared_div(%a: i32 {secret.secret}, %b: i32 {secret.secret},
                          %c: i32 {secret.secret}, %d: i32 {secret.secret}) -> (i32, i32) {
      %p = arith.muli %a, %b : i32
      %m0 = arith.divui %p, %c : i32
      %m1 = arith.divui %p, %d : i32
      return %m0, %m1 : i32, i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));
  auto func = module->lookupSymbol<func::FuncOp>("shared_div");
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);
  ASSERT_EQ(part->orderedOps.size(), 3u);
  EXPECT_EQ(analysis.getScheme(part->orderedOps[0]), Scheme::kSecretSharing);
  ASSERT_NE(analysis.getSelectedKernel(part->orderedOps[1]), nullptr);
  ASSERT_NE(analysis.getSelectedKernel(part->orderedOps[2]), nullptr);
  EXPECT_EQ(analysis.getSelectedKernel(part->orderedOps[1]).getSymName(),
            "div_gc");
  EXPECT_EQ(analysis.getSelectedKernel(part->orderedOps[2]).getSymName(),
            "div_gc");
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

TEST_F(MPCPartitionAnalysisTest, SupportsPublicConstantAndPartyBoundaries) {
  auto module = parseModule(R"mlir(
    func.func @scaled_loop(
        %x: i32 {mpc.party = #mpc.party<"server">},
        %y: i32 {mpc.party = #mpc.party<"client">})
        -> (i32 {mpc.party = #mpc.party<"all">}) {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      %zero = arith.constant 0 : i32
      %k = arith.constant 7 : i32
      %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %zero) -> (i32) {
        %p = arith.muli %x, %k : i32
        %s = arith.addi %acc, %p : i32
        %s2 = arith.addi %s, %y : i32
        scf.yield %s2 : i32
      }
      return %r : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("scaled_loop");
  ASSERT_TRUE(func);
  EXPECT_EQ(analysis.getScheme(func.getArgument(0)), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(func.getArgument(1)), Scheme::kSecretSharing);

  scf::ForOp forOp = nullptr;
  func.walk([&](scf::ForOp op) { forOp = op; });
  ASSERT_TRUE(forOp);
  EXPECT_EQ(analysis.getScheme(forOp.getRegionIterArg(0)),
            Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(forOp.getResult(0)), Scheme::kSecretSharing);
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);
  // Find the muli by constant %k and verify operand #1 has scheme recorded.
  bool checkedMul = false;
  for (Operation* op : part->orderedOps) {
    if (isa<arith::MulIOp>(op)) {
      EXPECT_EQ(analysis.getScheme(op), Scheme::kSecretSharing);
      const auto& assign = part->opAssignments.at(op);
      ASSERT_EQ(assign.operandSchemes.size(), 2u);
      EXPECT_EQ(assign.operandSchemes[1], Scheme::kSecretSharing);
      checkedMul = true;
    }
  }
  EXPECT_TRUE(checkedMul);
}

TEST_F(MPCPartitionAnalysisTest,
       CalibratedABYCostFormulasMatchExactGateCounts) {
  auto module = parseModule(R"mlir(
    func.func @ops(%a: i32, %b: i32) -> (i32, i32, i1) {
      %s = arith.addi %a, %b : i32
      %p = arith.muli %a, %b : i32
      %c = arith.cmpi ult, %a, %b : i32
      return %s, %p, %c : i32, i32, i1
    }
  )mlir");
  ASSERT_TRUE(module);
  auto func = module->lookupSymbol<func::FuncOp>("ops");
  auto it = func.front().begin();
  Operation* addOp = &*it++;
  Operation* mulOp = &*it++;
  Operation* cmpOp = &*it++;

  CostModelOptions opts;
  // Verify exact ABY half-gate AND counts and OT bandwidth formulas at i32.
  EXPECT_DOUBLE_EQ(
      getBuiltinOpCost(addOp, Scheme::kGarbledCircuit, 32, opts).bandwidth,
      31.0 * 256.0);
  EXPECT_DOUBLE_EQ(
      getBuiltinOpCost(mulOp, Scheme::kGarbledCircuit, 32, opts).bandwidth,
      1489.0 * 256.0);
  EXPECT_DOUBLE_EQ(
      getBuiltinOpCost(cmpOp, Scheme::kGarbledCircuit, 32, opts).bandwidth,
      32.0 * 256.0);
  EXPECT_DOUBLE_EQ(
      getBuiltinOpCost(mulOp, Scheme::kSecretSharing, 32, opts).bandwidth,
      10368.0);
  EXPECT_DOUBLE_EQ(getConversionCost(Scheme::kSecretSharing,
                                     Scheme::kGarbledCircuit, 32, opts)
                       .bandwidth,
                   24320.0);
  EXPECT_DOUBLE_EQ(getConversionCost(Scheme::kGarbledCircuit,
                                     Scheme::kSecretSharing, 32, opts)
                       .bandwidth,
                   6176.0);
}

TEST_F(MPCPartitionAnalysisTest, LoopParallelOpsKeepUnitMakespanLatency) {
  // Independent squared-distance computations inside a 16-iteration loop
  // execute in parallel in ABY (1 online mul round + 1 A->Y round), rather than
  // multiplying makespan by 16.
  auto module = parseModule(R"mlir(
    func.func @parallel_dist_loop(
        %qx: i32 {secret.secret}, %bx: i32 {secret.secret}) -> i32 {
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %big = arith.constant 4000000000 : i32
      %best = scf.for %i = %c0 to %c16 step %c1 iter_args(%bd = %big) -> (i32) {
        %ii = arith.index_cast %i : index to i32
        %px = arith.addi %bx, %ii : i32
        %dx = arith.subi %qx, %px : i32
        %d = arith.muli %dx, %dx : i32
        %lt = arith.cmpi ult, %d, %bd : i32
        %nbd = arith.select %lt, %d, %bd : i32
        scf.yield %nbd : i32
      }
      return %best : i32
    }
  )mlir");
  ASSERT_TRUE(module);

  CostModelOptions opts;
  opts.roundLatency = 500.0;
  MPCPartitionAnalysis analysis(module.get(), opts);
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto func = module->lookupSymbol<func::FuncOp>("parallel_dist_loop");
  const FunctionPartition* part = analysis.getPartition(func);
  ASSERT_NE(part, nullptr);
  // Critical-path makespan = 1 Arith mul round (500) + 1 A->Y round (500) =
  // 1000 us, NOT 16 * 1000 = 16000 us!
  EXPECT_DOUBLE_EQ(part->totalMakespan, 1000.0);
}

TEST_F(MPCPartitionAnalysisTest, ActivationFloorFlipsTinyClampSqOnLocalhost) {
  // min(a, b)^2: on localhost (very high bandwidth, 80 us/round), fixed Y->A +
  // Arith MT activation overhead exceeds the 1-mul Yao savings so All-Yao wins;
  // on a 100 Mbps LAN (bandwidthWeight=0.01), bandwidth savings dominate and
  // mixed Y->A + Arith mul wins.
  auto module = parseModule(R"mlir(
    func.func @clamp_sq(%a: i32 {secret.secret}, %b: i32 {secret.secret}) -> i32 {
      %lt = arith.cmpi slt, %a, %b : i32
      %m = arith.select %lt, %a, %b : i32
      %sq = arith.muli %m, %m : i32
      return %sq : i32
    }
  )mlir");
  ASSERT_TRUE(module);
  auto func = module->lookupSymbol<func::FuncOp>("clamp_sq");
  Operation* mulOp = nullptr;
  func.walk([&](arith::MulIOp op) { mulOp = op; });
  ASSERT_NE(mulOp, nullptr);

  // 100 Mbps LAN (default): mixed wins (mul in secret sharing).
  {
    MPCPartitionAnalysis lanAnalysis(module.get());
    ASSERT_TRUE(succeeded(lanAnalysis.solve()));
    EXPECT_EQ(lanAnalysis.getScheme(mulOp), Scheme::kSecretSharing);
  }

  // Localhost loopback (10 Gbps -> beta=0.0001 us/bit, 80 us/round): fixed
  // Y->B->A + MT_OT activation cost makes All-Yao faster.
  {
    CostModelOptions local;
    local.roundLatency = 80.0;
    local.bandwidthWeight = 0.0001;
    MPCPartitionAnalysis localAnalysis(module.get(), local);
    ASSERT_TRUE(succeeded(localAnalysis.solve()));
    EXPECT_EQ(localAnalysis.getScheme(mulOp), Scheme::kGarbledCircuit);
  }
}

TEST_F(MPCPartitionAnalysisTest, LinalgConv2DPublicVsPrivateWeights) {
  auto module = parseModule(R"mlir(
    #id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

    func.func @conv_public_weights(
        %x: tensor<1x3x8x8xi32> {secret.secret}) -> tensor<1x4x6x6xi32> {
      %c0 = arith.constant 0 : i32
      %w = arith.constant dense<1> : tensor<4x3x3x3xi32>
      %b = arith.constant dense<2> : tensor<4xi32>
      %empty = tensor.empty() : tensor<1x4x6x6xi32>
      %bias = linalg.broadcast ins(%b : tensor<4xi32>)
          outs(%empty : tensor<1x4x6x6xi32>) dimensions = [0, 2, 3]
      %conv = linalg.conv_2d_nchw_fchw
          {dilations = dense<1> : vector<2xi64>,
           strides = dense<1> : vector<2xi64>}
          ins(%x, %w : tensor<1x3x8x8xi32>, tensor<4x3x3x3xi32>)
          outs(%bias : tensor<1x4x6x6xi32>) -> tensor<1x4x6x6xi32>
      %relu = linalg.generic {
          indexing_maps = [#id4, #id4],
          iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
          ins(%conv : tensor<1x4x6x6xi32>)
          outs(%empty : tensor<1x4x6x6xi32>) {
      ^bb0(%in: i32, %out: i32):
        %pos = arith.cmpi sgt, %in, %c0 : i32
        %r = arith.select %pos, %in, %c0 : i32
        linalg.yield %r : i32
      } -> tensor<1x4x6x6xi32>
      return %relu : tensor<1x4x6x6xi32>
    }

    func.func @conv_private_weights(
        %x: tensor<1x3x8x8xi32> {mpc.party = #mpc.party<"client">},
        %w: tensor<4x3x3x3xi32> {mpc.party = #mpc.party<"server">})
        -> (tensor<1x4x6x6xi32> {mpc.party = #mpc.party<"all">}) {
      %c0 = arith.constant 0 : i32
      %b = arith.constant dense<2> : tensor<4xi32>
      %empty = tensor.empty() : tensor<1x4x6x6xi32>
      %bias = linalg.broadcast ins(%b : tensor<4xi32>)
          outs(%empty : tensor<1x4x6x6xi32>) dimensions = [0, 2, 3]
      %conv = linalg.conv_2d_nchw_fchw
          {dilations = dense<1> : vector<2xi64>,
           strides = dense<1> : vector<2xi64>}
          ins(%x, %w : tensor<1x3x8x8xi32>, tensor<4x3x3x3xi32>)
          outs(%bias : tensor<1x4x6x6xi32>) -> tensor<1x4x6x6xi32>
      %relu = linalg.generic {
          indexing_maps = [#id4, #id4],
          iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
          ins(%conv : tensor<1x4x6x6xi32>)
          outs(%empty : tensor<1x4x6x6xi32>) {
      ^bb0(%in: i32, %out: i32):
        %pos = arith.cmpi sgt, %in, %c0 : i32
        %r = arith.select %pos, %in, %c0 : i32
        linalg.yield %r : i32
      } -> tensor<1x4x6x6xi32>
      return %relu : tensor<1x4x6x6xi32>
    }
  )mlir");
  ASSERT_TRUE(module);

  CostModelOptions opts;
  opts.roundLatency = 500.0;
  opts.enableActivationCosts = false;
  MPCPartitionAnalysis analysis(module.get(), opts);
  ASSERT_TRUE(succeeded(analysis.solve()));

  auto pubFn = module->lookupSymbol<func::FuncOp>("conv_public_weights");
  auto privFn = module->lookupSymbol<func::FuncOp>("conv_private_weights");
  const FunctionPartition* pubPart = analysis.getPartition(pubFn);
  const FunctionPartition* privPart = analysis.getPartition(privFn);
  ASSERT_NE(pubPart, nullptr);
  ASSERT_NE(privPart, nullptr);

  // Public weights: conv is 0-round local linear work in secret sharing; only
  // the single A->Y conversion before ReLU costs 1 online round (500 us).
  linalg::Conv2DNchwFchwOp pubConv = nullptr;
  linalg::GenericOp pubRelu = nullptr;
  pubFn.walk([&](linalg::Conv2DNchwFchwOp op) { pubConv = op; });
  pubFn.walk([&](linalg::GenericOp op) { pubRelu = op; });
  ASSERT_TRUE(pubConv);
  ASSERT_TRUE(pubRelu);
  EXPECT_EQ(analysis.getScheme(pubConv), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(pubRelu), Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getConversions(pubConv.getResult(0)).size(), 1u);
  EXPECT_DOUBLE_EQ(pubPart->totalMakespan, 500.0);

  // Private weights: conv executes all 1*4*6*6*3*3*3 = 3888 muls in 1 parallel
  // Arith round (500 us) + 1 A->Y round (500 us) = 1000 us.
  linalg::Conv2DNchwFchwOp privConv = nullptr;
  linalg::GenericOp privRelu = nullptr;
  privFn.walk([&](linalg::Conv2DNchwFchwOp op) { privConv = op; });
  privFn.walk([&](linalg::GenericOp op) { privRelu = op; });
  ASSERT_TRUE(privConv);
  ASSERT_TRUE(privRelu);
  EXPECT_EQ(analysis.getScheme(privConv), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(privRelu), Scheme::kGarbledCircuit);
  EXPECT_DOUBLE_EQ(privPart->totalMakespan, 1000.0);
  // Bandwidth difference is exactly 3888 * MT_OT(i32) = 3888 * 10368 bits.
  EXPECT_NEAR(privPart->totalBandwidth - pubPart->totalBandwidth,
              3888.0 * 10368.0, 1e-3);
}

TEST_F(MPCPartitionAnalysisTest,
       BroadcastHoistsConversionAndPoolingSinksConversion) {
  auto module = parseModule(R"mlir(
    func.func @broadcast_hoist(
        %a: tensor<16xi32> {secret.secret},
        %b: tensor<16xi32> {secret.secret},
        %y: tensor<1x16x8x8xi32> {secret.secret}) -> tensor<1x16x8x8xi32> {
      %p = arith.muli %a, %b : tensor<16xi32>
      %empty = tensor.empty() : tensor<1x16x8x8xi32>
      %bc = linalg.broadcast ins(%p : tensor<16xi32>)
          outs(%empty : tensor<1x16x8x8xi32>) dimensions = [0, 2, 3]
      %m = arith.maxsi %bc, %y : tensor<1x16x8x8xi32>
      return %m : tensor<1x16x8x8xi32>
    }

    func.func @pooling_sink(
        %x: tensor<1x4x8x8xi32> {secret.secret},
        %y: tensor<1x4x8x8xi32> {secret.secret}) -> tensor<1x4x4x4xi32> {
      %c0 = arith.constant 0 : i32
      %c2 = arith.constant dense<2> : tensor<1x4x4x4xi32>
      %prod = arith.muli %x, %y : tensor<1x4x8x8xi32>
      %win = tensor.empty() : tensor<2x2xi32>
      %empty = tensor.empty() : tensor<1x4x4x4xi32>
      %zero = linalg.fill ins(%c0 : i32) outs(%empty : tensor<1x4x4x4xi32>)
          -> tensor<1x4x4x4xi32>
      %sum = linalg.pooling_nchw_sum
          {dilations = dense<1> : vector<2xi64>,
           strides = dense<2> : vector<2xi64>}
          ins(%prod, %win : tensor<1x4x8x8xi32>, tensor<2x2xi32>)
          outs(%zero : tensor<1x4x4x4xi32>) -> tensor<1x4x4x4xi32>
      %avg = arith.shrsi %sum, %c2 : tensor<1x4x4x4xi32>
      return %avg : tensor<1x4x4x4xi32>
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));

  // Broadcast: conversion happens on the 16-element vector BEFORE broadcast
  // rather than on the 1024-element tensor after broadcast.
  auto bcFn = module->lookupSymbol<func::FuncOp>("broadcast_hoist");
  arith::MulIOp bcMul = nullptr;
  linalg::BroadcastOp bcOp = nullptr;
  bcFn.walk([&](arith::MulIOp op) { bcMul = op; });
  bcFn.walk([&](linalg::BroadcastOp op) { bcOp = op; });
  ASSERT_TRUE(bcMul);
  ASSERT_TRUE(bcOp);
  EXPECT_EQ(analysis.getScheme(bcMul.getOperation()), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(bcOp.getOperation()), Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getConversions(bcMul.getResult()).size(), 1u);
  EXPECT_TRUE(analysis.getConversions(bcOp->getResult(0)).empty());

  // Pooling: conversion happens on the 64-element pooled tensor AFTER pooling
  // rather than on the 256-element tensor before pooling.
  auto poolFn = module->lookupSymbol<func::FuncOp>("pooling_sink");
  arith::MulIOp poolMul = nullptr;
  linalg::PoolingNchwSumOp poolOp = nullptr;
  arith::ShRSIOp shiftOp = nullptr;
  poolFn.walk([&](arith::MulIOp op) { poolMul = op; });
  poolFn.walk([&](linalg::PoolingNchwSumOp op) { poolOp = op; });
  poolFn.walk([&](arith::ShRSIOp op) { shiftOp = op; });
  ASSERT_TRUE(poolMul);
  ASSERT_TRUE(poolOp);
  ASSERT_TRUE(shiftOp);
  EXPECT_EQ(analysis.getScheme(poolMul.getOperation()), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(poolOp.getOperation()), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(shiftOp.getOperation()),
            Scheme::kGarbledCircuit);
  EXPECT_TRUE(analysis.getConversions(poolMul.getResult()).empty());
  EXPECT_EQ(analysis.getConversions(poolOp->getResult(0)).size(), 1u);
}

TEST_F(MPCPartitionAnalysisTest, FusedShiftReluAndMaxPoolStayInGarbledCircuit) {
  auto module = parseModule(R"mlir(
    #id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

    func.func @conv_shift_relu_maxpool(
        %x: tensor<1x2x8x8xi32> {secret.secret},
        %w: tensor<4x2x3x3xi32> {secret.secret}) -> tensor<1x4x3x3xi32> {
      %c0 = arith.constant 0 : i32
      %c8 = arith.constant 8 : i32
      %cmin = arith.constant -2147483648 : i32
      %e6 = tensor.empty() : tensor<1x4x6x6xi32>
      %z6 = linalg.fill ins(%c0 : i32) outs(%e6 : tensor<1x4x6x6xi32>)
          -> tensor<1x4x6x6xi32>
      %conv = linalg.conv_2d_nchw_fchw
          {dilations = dense<1> : vector<2xi64>,
           strides = dense<1> : vector<2xi64>}
          ins(%x, %w : tensor<1x2x8x8xi32>, tensor<4x2x3x3xi32>)
          outs(%z6 : tensor<1x4x6x6xi32>) -> tensor<1x4x6x6xi32>
      %act = linalg.generic {
          indexing_maps = [#id4, #id4],
          iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
          ins(%conv : tensor<1x4x6x6xi32>)
          outs(%e6 : tensor<1x4x6x6xi32>) {
      ^bb0(%in: i32, %out: i32):
        %sh = arith.shrsi %in, %c8 : i32
        %r = arith.maxsi %sh, %c0 : i32
        linalg.yield %r : i32
      } -> tensor<1x4x6x6xi32>
      %win = tensor.empty() : tensor<2x2xi32>
      %e3 = tensor.empty() : tensor<1x4x3x3xi32>
      %init = linalg.fill ins(%cmin : i32) outs(%e3 : tensor<1x4x3x3xi32>)
          -> tensor<1x4x3x3xi32>
      %pool = linalg.pooling_nchw_max
          {dilations = dense<1> : vector<2xi64>,
           strides = dense<2> : vector<2xi64>}
          ins(%act, %win : tensor<1x4x6x6xi32>, tensor<2x2xi32>)
          outs(%init : tensor<1x4x3x3xi32>) -> tensor<1x4x3x3xi32>
      return %pool : tensor<1x4x3x3xi32>
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));
  auto func = module->lookupSymbol<func::FuncOp>("conv_shift_relu_maxpool");
  linalg::Conv2DNchwFchwOp convOp = nullptr;
  linalg::GenericOp actOp = nullptr;
  linalg::PoolingNchwMaxOp poolOp = nullptr;
  func.walk([&](linalg::Conv2DNchwFchwOp op) { convOp = op; });
  func.walk([&](linalg::GenericOp op) { actOp = op; });
  func.walk([&](linalg::PoolingNchwMaxOp op) { poolOp = op; });
  ASSERT_TRUE(convOp);
  ASSERT_TRUE(actOp);
  ASSERT_TRUE(poolOp);

  EXPECT_EQ(analysis.getScheme(convOp), Scheme::kSecretSharing);
  EXPECT_EQ(analysis.getScheme(actOp), Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getScheme(poolOp), Scheme::kGarbledCircuit);
  EXPECT_EQ(analysis.getConversions(convOp.getResult(0)).size(), 1u);
  EXPECT_TRUE(analysis.getConversions(actOp.getResult(0)).empty());
}

TEST_F(MPCPartitionAnalysisTest, TensorKernelOverrideDiscoveredForLinalgOp) {
  auto module = parseModule(R"mlir(
    !additive = !secret_sharing.additive<i32>

    // A custom 0-communication kernel (modeling e.g. an HE/preprocessing
    // matrix multiplication) competes against the built-in secret_sharing
    // linalg.matmul candidate.
    mpc.kernel @fast_matmul(
        %lhs: tensor<4x4x!additive>,
        %rhs: tensor<4x4x!additive>,
        %init: tensor<4x4x!additive>) -> tensor<4x4x!additive> for "linalg.matmul" {
      %0 = secret_sharing.add %lhs, %init : tensor<4x4x!additive>
      mpc.yield %0 : tensor<4x4x!additive>
    }

    func.func @use_fast_matmul(
        %a: tensor<4x4xi32> {secret.secret},
        %b: tensor<4x4xi32> {secret.secret},
        %init: tensor<4x4xi32> {secret.secret}) -> tensor<4x4xi32> {
      %r = linalg.matmul
          ins(%a, %b : tensor<4x4xi32>, tensor<4x4xi32>)
          outs(%init : tensor<4x4xi32>) -> tensor<4x4xi32>
      return %r : tensor<4x4xi32>
    }
  )mlir");
  ASSERT_TRUE(module);

  MPCPartitionAnalysis analysis(module.get());
  ASSERT_TRUE(succeeded(analysis.solve()));
  auto func = module->lookupSymbol<func::FuncOp>("use_fast_matmul");
  linalg::MatmulOp matmulOp = nullptr;
  func.walk([&](linalg::MatmulOp op) { matmulOp = op; });
  ASSERT_TRUE(matmulOp);
  ASSERT_NE(analysis.getSelectedKernel(matmulOp), nullptr);
  EXPECT_EQ(analysis.getSelectedKernel(matmulOp).getSymName(), "fast_matmul");
}

TEST_F(MPCPartitionAnalysisTest, SecretTensorLoopAndReductionCycleMakespan) {
  auto module = parseModule(R"mlir(
    #vec = affine_map<(d0) -> (d0)>
    #scalar = affine_map<(d0) -> ()>

    func.func @tensor_loop(%x: tensor<2x2xi32> {secret.secret},
                           %y: tensor<2x2xi32> {secret.secret})
        -> tensor<2x2xi32> {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %x) -> (tensor<2x2xi32>) {
        %sq = arith.muli %acc, %acc : tensor<2x2xi32>
        scf.yield %sq : tensor<2x2xi32>
      }
      %m = arith.maxsi %r, %y : tensor<2x2xi32>
      return %m : tensor<2x2xi32>
    }

    func.func @dot_product(%a: tensor<8xi32> {secret.secret},
                           %b: tensor<8xi32> {secret.secret},
                           %init: tensor<i32> {secret.secret}) -> tensor<i32> {
      %r = linalg.generic {
          indexing_maps = [#vec, #vec, #scalar],
          iterator_types = ["reduction"]}
          ins(%a, %b : tensor<8xi32>, tensor<8xi32>)
          outs(%init : tensor<i32>) {
      ^bb0(%x: i32, %y: i32, %acc: i32):
        %p = arith.muli %x, %y : i32
        %s = arith.addi %acc, %p : i32
        linalg.yield %s : i32
      } -> tensor<i32>
      return %r : tensor<i32>
    }

    func.func @product_reduction(%a: tensor<8xi32> {secret.secret},
                                 %init: tensor<i32> {secret.secret})
        -> tensor<i32> {
      %r = linalg.generic {
          indexing_maps = [#vec, #scalar],
          iterator_types = ["reduction"]}
          ins(%a : tensor<8xi32>)
          outs(%init : tensor<i32>) {
      ^bb0(%x: i32, %acc: i32):
        %p = arith.muli %acc, %x : i32
        linalg.yield %p : i32
      } -> tensor<i32>
      return %r : tensor<i32>
    }
  )mlir");
  ASSERT_TRUE(module);

  CostModelOptions opts;
  opts.roundLatency = 500.0;
  opts.enableActivationCosts = false;
  MPCPartitionAnalysis analysis(module.get(), opts);
  ASSERT_TRUE(succeeded(analysis.solve()));

  // Tensor loop: 4 sequential Arith mul rounds + 1 A->Y conversion outside loop
  // = 2500 us.
  auto loopFn = module->lookupSymbol<func::FuncOp>("tensor_loop");
  const FunctionPartition* loopPart = analysis.getPartition(loopFn);
  ASSERT_NE(loopPart, nullptr);
  EXPECT_DOUBLE_EQ(loopPart->totalMakespan, 2500.0);

  // Dot product: all 8 muls are independent of %acc, so makespan = 1 round
  // (500 us).
  auto dotFn = module->lookupSymbol<func::FuncOp>("dot_product");
  const FunctionPartition* dotPart = analysis.getPartition(dotFn);
  ASSERT_NE(dotPart, nullptr);
  EXPECT_DOUBLE_EQ(dotPart->totalMakespan, 500.0);

  // Product reduction: each mul depends on %acc, so makespan = 8 rounds
  // (4000 us).
  auto prodFn = module->lookupSymbol<func::FuncOp>("product_reduction");
  const FunctionPartition* prodPart = analysis.getPartition(prodFn);
  ASSERT_NE(prodPart, nullptr);
  EXPECT_DOUBLE_EQ(prodPart->totalMakespan, 4000.0);
}

}  // namespace
}  // namespace mpc
}  // namespace heir
}  // namespace mlir
