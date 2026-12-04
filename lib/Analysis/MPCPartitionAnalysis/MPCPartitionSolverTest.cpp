#include <vector>

#include "gtest/gtest.h"  // from @googletest
#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionSolver.h"

namespace mlir {
namespace heir {
namespace mpc {
namespace {

constexpr SchemeId kSS = 0;
constexpr SchemeId kGC = 1;

ValueSpec makeValue(const std::string& name, Cost ssToGc, Cost gcToSs) {
  ValueSpec v;
  v.name = name;
  v.conversions = {
      {kSS, kGC, ssToGc},
      {kGC, kSS, gcToSs},
  };
  return v;
}

TEST(MPCPartitionSolverTest, SingleOpPrefersCheaperScheme) {
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.schemeNames = {"ss", "gc"};
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost conv{100.0, 0.0};
  problem.values = {
      makeValue("a", conv, conv),
      makeValue("b", conv, conv),
      makeValue("out", conv, conv),
  };
  problem.ops = {
      OpSpec{
          .name = "mul",
          .operands = {0, 1},
          .results = {2},
          .candidates =
              {
                  {"ss_mul", {kSS, kSS}, {kSS}, {10.0, 1.0}},
                  {"gc_mul", {kGC, kGC}, {kGC}, {500.0, 0.1}},
              },
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.opCandidate[0], 0);
  EXPECT_EQ(sol.valueNativeScheme[0], kSS);
  EXPECT_EQ(sol.valueNativeScheme[1], kSS);
  EXPECT_EQ(sol.valueNativeScheme[2], kSS);
  EXPECT_TRUE(sol.valueConversions[0].empty());
  EXPECT_TRUE(sol.valueConversions[1].empty());
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 10.0);
  EXPECT_DOUBLE_EQ(sol.totalLatency, 1.0);
}

TEST(MPCPartitionSolverTest,
     AvoidsConversionWhenSingleCheapOpPrecedesForcedGC) {
  // add(a, b) followed by cmp(sum, c):
  // - SS add + SS->GC convert (120) + GC cmp (80) = 200
  // - GC add (80) + GC cmp (80) = 160 -> all-GC should win.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.schemeNames = {"ss", "gc"};
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost ssToGc{120.0, 0.0};
  Cost gcToSs{100.0, 0.0};
  problem.values = {
      makeValue("a", ssToGc, gcToSs),    // 0
      makeValue("b", ssToGc, gcToSs),    // 1
      makeValue("c", ssToGc, gcToSs),    // 2
      makeValue("sum", ssToGc, gcToSs),  // 3
      makeValue("cmp", ssToGc, gcToSs),  // 4
  };
  problem.ops = {
      OpSpec{
          .name = "add",
          .operands = {0, 1},
          .results = {3},
          .candidates =
              {
                  {"ss_add", {kSS, kSS}, {kSS}, {0.0, 0.0}},
                  {"gc_add", {kGC, kGC}, {kGC}, {80.0, 0.0}},
              },
      },
      OpSpec{
          .name = "cmp",
          .operands = {3, 2},
          .results = {4},
          .candidates =
              {
                  {"gc_cmp", {kGC, kGC}, {kGC}, {80.0, 0.0}},
              },
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.opCandidate[0], 1);  // gc_add
  EXPECT_EQ(sol.opCandidate[1], 0);  // gc_cmp
  EXPECT_EQ(sol.valueNativeScheme[3], kGC);
  EXPECT_TRUE(sol.valueConversions[3].empty());
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 160.0);
}

TEST(MPCPartitionSolverTest, ConvertsWhenMultipleFreeOpsAmortizeConversion) {
  // (a + b + c) < d:
  // - All GC: 2 * 80 + 80 = 240
  // - 2 SS adds (0) + 1 SS->GC convert (120) + GC cmp (80) = 200 -> mixed wins.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.schemeNames = {"ss", "gc"};
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost ssToGc{120.0, 0.0};
  Cost gcToSs{100.0, 0.0};
  problem.values = {
      makeValue("a", ssToGc, gcToSs),     // 0
      makeValue("b", ssToGc, gcToSs),     // 1
      makeValue("c", ssToGc, gcToSs),     // 2
      makeValue("d", ssToGc, gcToSs),     // 3
      makeValue("sum1", ssToGc, gcToSs),  // 4
      makeValue("sum2", ssToGc, gcToSs),  // 5
      makeValue("cmp", ssToGc, gcToSs),   // 6
  };
  problem.ops = {
      OpSpec{
          .name = "add1",
          .operands = {0, 1},
          .results = {4},
          .candidates =
              {
                  {"ss_add", {kSS, kSS}, {kSS}, {0.0, 0.0}},
                  {"gc_add", {kGC, kGC}, {kGC}, {80.0, 0.0}},
              },
      },
      OpSpec{
          .name = "add2",
          .operands = {4, 2},
          .results = {5},
          .candidates =
              {
                  {"ss_add", {kSS, kSS}, {kSS}, {0.0, 0.0}},
                  {"gc_add", {kGC, kGC}, {kGC}, {80.0, 0.0}},
              },
      },
      OpSpec{
          .name = "cmp",
          .operands = {5, 3},
          .results = {6},
          .candidates =
              {
                  {"gc_cmp", {kGC, kGC}, {kGC}, {80.0, 0.0}},
              },
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.opCandidate[0], 0);  // ss_add
  EXPECT_EQ(sol.opCandidate[1], 0);  // ss_add
  EXPECT_EQ(sol.opCandidate[2], 0);  // gc_cmp
  EXPECT_EQ(sol.valueNativeScheme[5], kSS);
  EXPECT_EQ(sol.valueConversions[5], std::vector<SchemeId>({kGC}));
  EXPECT_EQ(sol.valueNativeScheme[3], kGC);  // d enters directly in GC
  EXPECT_TRUE(sol.valueConversions[3].empty());
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 200.0);
}

TEST(MPCPartitionSolverTest, SharedConversionForFanOut) {
  // Value `prod` is produced in SS (cheap mul) and consumed by TWO GC cmp ops.
  // A single SS->GC conversion of `prod` should be charged once (120), not
  // twice (240).
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost ssToGc{120.0, 0.0};
  Cost gcToSs{120.0, 0.0};
  problem.values = {
      makeValue("a", ssToGc, gcToSs),     // 0
      makeValue("b", ssToGc, gcToSs),     // 1
      makeValue("c", ssToGc, gcToSs),     // 2
      makeValue("d", ssToGc, gcToSs),     // 3
      makeValue("prod", ssToGc, gcToSs),  // 4
      makeValue("cmp1", ssToGc, gcToSs),  // 5
      makeValue("cmp2", ssToGc, gcToSs),  // 6
  };
  problem.ops = {
      OpSpec{
          .name = "mul",
          .operands = {0, 1},
          .results = {4},
          .candidates =
              {
                  {"ss_mul", {kSS, kSS}, {kSS}, {20.0, 0.0}},
                  {"gc_mul", {kGC, kGC}, {kGC}, {200.0, 0.0}},
              },
      },
      OpSpec{
          .name = "cmp1",
          .operands = {4, 2},
          .results = {5},
          .candidates = {{"gc_cmp", {kGC, kGC}, {kGC}, {50.0, 0.0}}},
      },
      OpSpec{
          .name = "cmp2",
          .operands = {4, 3},
          .results = {6},
          .candidates = {{"gc_cmp", {kGC, kGC}, {kGC}, {50.0, 0.0}}},
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  // SS mul (20) + 1 shared conversion (120) + 2 cmps (100) = 240
  // vs GC mul (200) + 2 cmps (100) = 300.
  // If the conversion were charged per edge (2 * 120 = 240), SS would cost
  // 360 and erroneously lose to GC!
  EXPECT_EQ(sol.opCandidate[0], 0);  // ss_mul
  EXPECT_EQ(sol.valueNativeScheme[4], kSS);
  EXPECT_EQ(sol.valueConversions[4], std::vector<SchemeId>({kGC}));
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 240.0);
}

TEST(MPCPartitionSolverTest, ParallelVsSequentialCriticalPathLatency) {
  // Two independent muls in parallel vs a chain of 3 sequential muls.
  // In SS: bw = 10, lat = 100.
  // In GC: bw = 200, lat = 1.
  // With latencyWeight = 1.0, bandwidthWeight = 1.0:
  // - 2 parallel muls:
  //     SS: bw = 20, makespan = 100 -> obj = 120 (wins!)
  //     GC: bw = 400, makespan = 1 -> obj = 401
  // - 3 sequential muls:
  //     SS: bw = 30, makespan = 300 -> obj = 330
  //     GC: bw = 600, makespan = 3 -> obj = 603 (wait: increase latencyWeight!)
  // With latencyWeight = 3.0, bandwidthWeight = 1.0:
  // - 2 parallel muls:
  //     SS: 3*100 + 20 = 320 < GC: 3*1 + 400 = 403 -> SS wins!
  // - 3 sequential muls:
  //     SS: 3*300 + 30 = 930 > GC: 3*3 + 600 = 609 -> GC wins!
  Cost conv{50.0, 100.0};

  // Case 1: 2 parallel muls.
  {
    PartitionProblem p;
    p.numSchemes = 2;
    p.latencyWeight = 3.0;
    p.bandwidthWeight = 1.0;
    p.values = {
        makeValue("a", conv, conv),  makeValue("b", conv, conv),
        makeValue("c", conv, conv),  makeValue("d", conv, conv),
        makeValue("p0", conv, conv), makeValue("p1", conv, conv),
    };
    p.ops = {
        OpSpec{"mul0",
               {0, 1},
               {4},
               {{"ss", {kSS, kSS}, {kSS}, {10.0, 100.0}},
                {"gc", {kGC, kGC}, {kGC}, {200.0, 1.0}}}},
        OpSpec{"mul1",
               {2, 3},
               {5},
               {{"ss", {kSS, kSS}, {kSS}, {10.0, 100.0}},
                {"gc", {kGC, kGC}, {kGC}, {200.0, 1.0}}}},
    };
    PartitionSolution sol = solvePartitionProblem(p);
    ASSERT_TRUE(sol.feasible);
    ASSERT_TRUE(sol.optimal);
    EXPECT_EQ(sol.opCandidate[0], 0);
    EXPECT_EQ(sol.opCandidate[1], 0);
    EXPECT_DOUBLE_EQ(sol.totalLatency, 100.0);  // parallel!
    EXPECT_DOUBLE_EQ(sol.totalBandwidth, 20.0);
    EXPECT_DOUBLE_EQ(sol.objectiveValue, 320.0);
  }

  // Case 2: 3 sequential muls.
  {
    PartitionProblem p;
    p.numSchemes = 2;
    p.latencyWeight = 3.0;
    p.bandwidthWeight = 1.0;
    p.values = {
        makeValue("a", conv, conv),  makeValue("b", conv, conv),
        makeValue("p0", conv, conv), makeValue("p1", conv, conv),
        makeValue("p2", conv, conv),
    };
    p.ops = {
        OpSpec{"mul0",
               {0, 1},
               {2},
               {{"ss", {kSS, kSS}, {kSS}, {10.0, 100.0}},
                {"gc", {kGC, kGC}, {kGC}, {200.0, 1.0}}}},
        OpSpec{"mul1",
               {2, 1},
               {3},
               {{"ss", {kSS, kSS}, {kSS}, {10.0, 100.0}},
                {"gc", {kGC, kGC}, {kGC}, {200.0, 1.0}}}},
        OpSpec{"mul2",
               {3, 1},
               {4},
               {{"ss", {kSS, kSS}, {kSS}, {10.0, 100.0}},
                {"gc", {kGC, kGC}, {kGC}, {200.0, 1.0}}}},
    };
    PartitionSolution sol = solvePartitionProblem(p);
    ASSERT_TRUE(sol.feasible);
    ASSERT_TRUE(sol.optimal);
    EXPECT_EQ(sol.opCandidate[0], 1);  // GC
    EXPECT_EQ(sol.opCandidate[1], 1);  // GC
    EXPECT_EQ(sol.opCandidate[2], 1);  // GC
    EXPECT_DOUBLE_EQ(sol.totalLatency, 3.0);
    EXPECT_DOUBLE_EQ(sol.totalBandwidth, 600.0);
    EXPECT_DOUBLE_EQ(sol.objectiveValue, 609.0);
  }
}

TEST(MPCPartitionSolverTest, PinnedMixedSchemeKernel) {
  // Models a pinned kernel like @less_than_garbled that takes SS inputs and
  // produces a GC output, sandwiched between an unpinned add and a GC select.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost conv{120.0, 1.0};
  problem.values = {
      makeValue("a", conv, conv),     // 0
      makeValue("b", conv, conv),     // 1
      makeValue("c", conv, conv),     // 2
      makeValue("sum", conv, conv),   // 3
      makeValue("cond", conv, conv),  // 4
      makeValue("l0", conv, conv),    // 5
      makeValue("l1", conv, conv),    // 6
      makeValue("res", conv, conv),   // 7
  };
  problem.ops = {
      OpSpec{
          .name = "add",
          .operands = {0, 1},
          .results = {3},
          .candidates =
              {
                  {"ss_add", {kSS, kSS}, {kSS}, {0.0, 0.0}},
                  {"gc_add", {kGC, kGC}, {kGC}, {80.0, 0.0}},
              },
      },
      OpSpec{
          .name = "pinned_cmp",
          .operands = {3, 2},
          .results = {4},
          // Single candidate: pinned kernel taking SS inputs and returning GC.
          .candidates = {{"kernel_lt", {kSS, kSS}, {kGC}, {320.0, 1.0}}},
      },
      OpSpec{
          .name = "select",
          .operands = {4, 5, 6},
          .results = {7},
          .candidates = {{"gc_sel", {kGC, kGC, kGC}, {kGC}, {80.0, 0.0}}},
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  // Because pinned_cmp requires SS inputs, add MUST stay in SS to avoid
  // converting back to SS, and c enters as SS; l0/l1 enter as GC.
  EXPECT_EQ(sol.opCandidate[0], 0);  // ss_add
  EXPECT_EQ(sol.valueNativeScheme[0], kSS);
  EXPECT_EQ(sol.valueNativeScheme[1], kSS);
  EXPECT_EQ(sol.valueNativeScheme[2], kSS);
  EXPECT_EQ(sol.valueNativeScheme[3], kSS);
  EXPECT_EQ(sol.valueNativeScheme[4], kGC);
  EXPECT_EQ(sol.valueNativeScheme[5], kGC);
  EXPECT_EQ(sol.valueNativeScheme[6], kGC);
  EXPECT_EQ(sol.valueNativeScheme[7], kGC);
  for (int v = 0; v < 8; ++v) {
    EXPECT_TRUE(sol.valueConversions[v].empty()) << "value " << v;
  }
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 400.0);
}

TEST(MPCPartitionSolverTest, PinnedInputAndOutputSchemes) {
  // Input pinned to SS, output pinned to GC, single free op in between.
  // Conversion must happen either before or after the op; if SS->GC is
  // cheaper on the output than on two inputs, the op runs in SS and converts
  // its output.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost conv{100.0, 0.0};
  problem.values = {
      makeValue("a", conv, conv),
      makeValue("b", conv, conv),
      makeValue("out", conv, conv),
  };
  problem.values[0].allowedInputSchemes = {kSS};
  problem.values[1].allowedInputSchemes = {kSS};
  problem.values[2].requiredOutputScheme = kGC;

  problem.ops = {
      OpSpec{
          .name = "add",
          .operands = {0, 1},
          .results = {2},
          .candidates =
              {
                  {"ss_add", {kSS, kSS}, {kSS}, {0.0, 0.0}},
                  {"gc_add", {kGC, kGC}, {kGC}, {0.0, 0.0}},
              },
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.opCandidate[0], 0);  // ss_add, 1 conversion on output (100)
  EXPECT_TRUE(sol.valueConversions[0].empty());
  EXPECT_TRUE(sol.valueConversions[1].empty());
  EXPECT_EQ(sol.valueConversions[2], std::vector<SchemeId>({kGC}));
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 100.0);
}

TEST(MPCPartitionSolverTest, ThreeSchemesWithAsymmetricConversions) {
  // Verifies the solver is not hardcoded to 2 schemes (e.g. A=0, B=1, Y=2).
  // Op0 outputs A; Op1 requires Y. Direct A->Y costs 500, while Op0 has an
  // alternative in B costing 10 and B->Y costs 20.
  constexpr SchemeId kA = 0;
  constexpr SchemeId kB = 1;
  constexpr SchemeId kY = 2;

  PartitionProblem problem;
  problem.numSchemes = 3;
  problem.schemeNames = {"A", "B", "Y"};
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  auto makeVal3 = [](const std::string& name) {
    ValueSpec v;
    v.name = name;
    v.conversions = {
        {kA, kY, {500.0, 0.0}},
        {kB, kY, {20.0, 0.0}},
        {kA, kB, {50.0, 0.0}},
    };
    return v;
  };
  problem.values = {makeVal3("x"), makeVal3("y"), makeVal3("z")};
  problem.ops = {
      OpSpec{
          .name = "op0",
          .operands = {0},
          .results = {1},
          .candidates =
              {
                  {"in_A", {kA}, {kA}, {0.0, 0.0}},
                  {"in_B", {kB}, {kB}, {10.0, 0.0}},
              },
      },
      OpSpec{
          .name = "op1",
          .operands = {1},
          .results = {2},
          .candidates = {{"in_Y", {kY}, {kY}, {5.0, 0.0}}},
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.opCandidate[0], 1);  // in_B
  EXPECT_EQ(sol.valueNativeScheme[0], kB);
  EXPECT_EQ(sol.valueNativeScheme[1], kB);
  EXPECT_EQ(sol.valueConversions[1], std::vector<SchemeId>({kY}));
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 35.0);
}

TEST(MPCPartitionSolverTest, InfeasibleWhenRequiredConversionForbidden) {
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.values.resize(2);  // No conversions allowed!
  problem.values[0].allowedInputSchemes = {kSS};
  problem.ops = {
      OpSpec{
          .name = "only_gc",
          .operands = {0},
          .results = {1},
          .candidates = {{"gc", {kGC}, {kGC}, {10.0, 1.0}}},
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  EXPECT_FALSE(sol.feasible);
}

TEST(MPCPartitionSolverTest, RejectsCycleInOpGraph) {
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.values.resize(2);
  problem.ops = {
      OpSpec{"op0", {1}, {0}, {{"ss", {kSS}, {kSS}, {1.0, 1.0}}}},
      OpSpec{"op1", {0}, {1}, {{"ss", {kSS}, {kSS}, {1.0, 1.0}}}},
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  EXPECT_FALSE(sol.feasible);
}

TEST(MPCPartitionSolverTest, SameOperandUsedInTwoSchemesByOneOp) {
  // Op takes (x, x) where operand 0 must be SS and operand 1 must be GC.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost ssToGc{120.0, 1.0};
  Cost gcToSs{90.0, 1.0};
  problem.values = {
      makeValue("x", ssToGc, gcToSs),
      makeValue("out", ssToGc, gcToSs),
  };
  problem.ops = {
      OpSpec{
          .name = "mixed",
          .operands = {0, 0},
          .results = {1},
          .candidates = {{"mixed_cand", {kSS, kGC}, {kGC}, {10.0, 1.0}}},
      },
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  // Starting x in GC and converting GC->SS (90) beats starting in SS and
  // converting SS->GC (120).
  EXPECT_EQ(sol.valueNativeScheme[0], kGC);
  EXPECT_EQ(sol.valueConversions[0], std::vector<SchemeId>({kSS}));
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 100.0);
}

TEST(MPCPartitionSolverTest, ConversionLatencyEntersCriticalPath) {
  // Chain: op0 (SS, lat=10) -> convert (SS->GC, lat=50) -> op1 (GC, lat=5).
  // Total critical-path latency must be 10 + 50 + 5 = 65.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 1.0;
  problem.bandwidthWeight = 0.0;

  Cost ssToGc{100.0, 50.0};
  Cost gcToSs{100.0, 50.0};
  problem.values = {
      makeValue("x", ssToGc, gcToSs),
      makeValue("mid", ssToGc, gcToSs),
      makeValue("out", ssToGc, gcToSs),
  };
  problem.ops = {
      OpSpec{"op0", {0}, {1}, {{"ss", {kSS}, {kSS}, {0.0, 10.0}}}},
      OpSpec{"op1", {1}, {2}, {{"gc", {kGC}, {kGC}, {0.0, 5.0}}}},
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_DOUBLE_EQ(sol.opStartTime[0], 0.0);
  EXPECT_DOUBLE_EQ(sol.opEndTime[0], 10.0);
  EXPECT_DOUBLE_EQ(sol.opStartTime[1], 60.0);
  EXPECT_DOUBLE_EQ(sol.opEndTime[1], 65.0);
  EXPECT_DOUBLE_EQ(sol.totalLatency, 65.0);
  EXPECT_DOUBLE_EQ(sol.objectiveValue, 65.0);
}

TEST(MPCPartitionSolverTest, MultiResultOpWithDifferentSchemes) {
  // op0 produces two results: result 0 in SS and result 1 in GC.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost conv{50.0, 1.0};
  problem.values = {
      makeValue("x", conv, conv),  makeValue("r0", conv, conv),
      makeValue("r1", conv, conv), makeValue("y0", conv, conv),
      makeValue("y1", conv, conv),
  };
  problem.ops = {
      OpSpec{
          "split", {0}, {1, 2}, {{"split_k", {kSS}, {kSS, kGC}, {5.0, 1.0}}}},
      OpSpec{"use_ss", {1}, {3}, {{"ss", {kSS}, {kSS}, {1.0, 0.0}}}},
      OpSpec{"use_gc", {2}, {4}, {{"gc", {kGC}, {kGC}, {2.0, 0.0}}}},
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.valueNativeScheme[1], kSS);
  EXPECT_EQ(sol.valueNativeScheme[2], kGC);
  EXPECT_TRUE(sol.valueConversions[1].empty());
  EXPECT_TRUE(sol.valueConversions[2].empty());
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 8.0);
}

TEST(MPCPartitionSolverTest, EmptyOpsPassthroughInput) {
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 1.0;
  problem.bandwidthWeight = 1.0;

  Cost conv{10.0, 5.0};
  problem.values = {makeValue("x", conv, conv)};
  problem.values[0].allowedInputSchemes = {kSS};
  problem.values[0].requiredOutputScheme = kGC;

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.valueNativeScheme[0], kSS);
  EXPECT_EQ(sol.valueConversions[0], std::vector<SchemeId>({kGC}));
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 10.0);
  EXPECT_DOUBLE_EQ(sol.totalLatency, 5.0);
  EXPECT_DOUBLE_EQ(sol.objectiveValue, 15.0);
}

TEST(MPCPartitionSolverTest, LinkedGroupLoopHoistsConversionOut) {
  // Models a loop with trip count 10:
  //   %in = gc_only(%x)                    [weight 1]
  //   %res = loop(%acc = %in) {
  //     %next = ss_only(%acc)              [weight 10]
  //     yield %next
  //   }
  //   %out = gc_only(%res)                 [weight 1]
  //
  // Keeping {%acc, %res} in SS pays 1 GC->SS before the loop (100) + 1 SS->GC
  // after the loop (100) = 200. Keeping {%acc, %res} in GC would pay 2 * 10
  // conversions inside the loop (2000).
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.schemeNames = {"ss", "gc"};
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost outerConv{100.0, 1.0};
  Cost innerConv{1000.0, 10.0};  // 10 iterations
  problem.values = {
      makeValue("x", outerConv, outerConv),     // 0: func arg
      makeValue("in", outerConv, outerConv),    // 1: pre-loop gc_only result
      makeValue("acc", innerConv, innerConv),   // 2: loop iter_arg (weight 10)
      makeValue("next", innerConv, innerConv),  // 3: loop body op result (w=10)
      makeValue("res", outerConv, outerConv),   // 4: loop result (weight 1)
      makeValue("out", outerConv, outerConv),   // 5: post-loop gc_only result
  };
  problem.linkedValueGroups = {{2, 4}};
  problem.ops = {
      OpSpec{"pre_gc", {0}, {1}, {{"gc", {kGC}, {kGC}, {10.0, 0.0}}}},
      OpSpec{"body_ss", {2}, {3}, {{"ss", {kSS}, {kSS}, {100.0, 0.0}}}},
      OpSpec{"post_gc", {4}, {5}, {{"gc", {kGC}, {kGC}, {10.0, 0.0}}}},
  };
  problem.forwardEdges = {
      ForwardEdge{1, 2, /*isAcyclicDependency=*/true},
      ForwardEdge{1, 4, /*isAcyclicDependency=*/true},
      ForwardEdge{3, 2, /*isAcyclicDependency=*/false},  // backedge
      ForwardEdge{3, 4, /*isAcyclicDependency=*/true},
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.valueNativeScheme[2], kSS);
  EXPECT_EQ(sol.valueNativeScheme[4], kSS);
  // Conversions land outside the loop on `in` (1) and `res` (4), NOT inside.
  EXPECT_EQ(sol.valueConversions[1], std::vector<SchemeId>({kSS}));
  EXPECT_TRUE(sol.valueConversions[2].empty());
  EXPECT_TRUE(sol.valueConversions[3].empty());
  EXPECT_EQ(sol.valueConversions[4], std::vector<SchemeId>({kGC}));
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 10.0 + 100.0 + 10.0 + 100.0 + 100.0);
}

TEST(MPCPartitionSolverTest, ForwardEdgeBranchConvertsOnlyMismatchedBranch) {
  // Models scf.if: then produces SS (bw=10), else produces GC (bw=20),
  // post-if consumer requires GC. Picking GC for `if_res` converts only
  // `then_val` (100), vs picking SS which would convert `else_val` (100) AND
  // `if_res` (100).
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 0.0;
  problem.bandwidthWeight = 1.0;

  Cost conv{100.0, 1.0};
  problem.values = {
      makeValue("x", conv, conv),         // 0
      makeValue("y", conv, conv),         // 1
      makeValue("then_val", conv, conv),  // 2
      makeValue("else_val", conv, conv),  // 3
      makeValue("if_res", conv, conv),    // 4
      makeValue("out", conv, conv),       // 5
  };
  problem.linkedValueGroups = {{4}};
  problem.ops = {
      OpSpec{"then_ss", {0}, {2}, {{"ss", {kSS}, {kSS}, {10.0, 0.0}}}},
      OpSpec{"else_gc", {1}, {3}, {{"gc", {kGC}, {kGC}, {20.0, 0.0}}}},
      OpSpec{"post_gc", {4}, {5}, {{"gc", {kGC}, {kGC}, {5.0, 0.0}}}},
  };
  problem.forwardEdges = {
      ForwardEdge{2, 4, true},
      ForwardEdge{3, 4, true},
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_EQ(sol.valueNativeScheme[4], kGC);
  EXPECT_EQ(sol.valueConversions[2], std::vector<SchemeId>({kGC}));
  EXPECT_TRUE(sol.valueConversions[3].empty());
  EXPECT_TRUE(sol.valueConversions[4].empty());
  EXPECT_DOUBLE_EQ(sol.totalBandwidth, 135.0);
}

TEST(MPCPartitionSolverTest, ForwardEdgeLatencyPropagatesThroughLoop) {
  // pre_op (SS, lat=10) -> loop iter_arg/res (pinned GC!) ->
  //   body_op (GC, lat=40) -> exit -> post_op (GC, lat=5)
  // Entry conversion (SS->GC, lat=50) must enter the critical path:
  //   totalLatency = 10 + 50 + 40 + 5 = 105.
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.latencyWeight = 1.0;
  problem.bandwidthWeight = 0.0;

  Cost conv{10.0, 50.0};
  problem.values = {
      makeValue("x", conv, conv),     // 0
      makeValue("pre", conv, conv),   // 1
      makeValue("acc", conv, conv),   // 2
      makeValue("next", conv, conv),  // 3
      makeValue("res", conv, conv),   // 4
      makeValue("post", conv, conv),  // 5
  };
  problem.values[2].allowedInputSchemes = {kGC};
  problem.linkedValueGroups = {{2, 4}};
  problem.ops = {
      OpSpec{"pre_op", {0}, {1}, {{"ss", {kSS}, {kSS}, {0.0, 10.0}}}},
      OpSpec{"body_op", {2}, {3}, {{"gc", {kGC}, {kGC}, {0.0, 40.0}}}},
      OpSpec{"post_op", {4}, {5}, {{"gc", {kGC}, {kGC}, {0.0, 5.0}}}},
  };
  problem.forwardEdges = {
      ForwardEdge{1, 2, true},
      ForwardEdge{1, 4, true},
      ForwardEdge{3, 2, false},
      ForwardEdge{3, 4, true},
  };

  PartitionSolution sol = solvePartitionProblem(problem);
  ASSERT_TRUE(sol.feasible);
  ASSERT_TRUE(sol.optimal);
  EXPECT_DOUBLE_EQ(sol.opStartTime[0], 0.0);
  EXPECT_DOUBLE_EQ(sol.opEndTime[0], 10.0);
  EXPECT_DOUBLE_EQ(sol.opStartTime[1], 60.0);
  EXPECT_DOUBLE_EQ(sol.opEndTime[1], 100.0);
  EXPECT_DOUBLE_EQ(sol.opStartTime[2], 100.0);
  EXPECT_DOUBLE_EQ(sol.opEndTime[2], 105.0);
  EXPECT_DOUBLE_EQ(sol.totalLatency, 105.0);
}

TEST(MPCPartitionSolverTest, LinkedGroupConflictingAllowedSchemesInfeasible) {
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.values.resize(2);
  problem.values[0].allowedInputSchemes = {kSS};
  problem.values[1].allowedInputSchemes = {kGC};
  problem.linkedValueGroups = {{0, 1}};

  PartitionSolution sol = solvePartitionProblem(problem);
  EXPECT_FALSE(sol.feasible);
}

TEST(MPCPartitionSolverTest, DebugModelDumpPopulatedWhenRequested) {
  PartitionProblem problem;
  problem.numSchemes = 2;
  problem.schemeNames = {"ss", "gc"};
  problem.values = {makeValue("x", {10.0, 1.0}, {10.0, 1.0}),
                    makeValue("y", {10.0, 1.0}, {10.0, 1.0})};
  problem.ops = {
      OpSpec{"op0", {0}, {1}, {{"ss", {kSS}, {kSS}, {5.0, 2.0}}}},
  };

  std::string modelDump;
  PartitionSolution sol = solvePartitionProblem(problem, &modelDump);
  ASSERT_TRUE(sol.feasible);
  EXPECT_FALSE(modelDump.empty());
}

TEST(MPCPartitionSolverTest, ActivationCostChargedOnceAcrossMultipleOps) {
  // Two independent ops: scheme 0 costs (10 BW, 0 lat) per op plus a one-time
  // activation cost of (100 BW, 0 lat, 0 compute); scheme 1 costs (80 BW, 0
  // lat) per op with no activation cost.
  // - For 1 op: scheme 0 = 110 > scheme 1 = 80 -> picks scheme 1.
  // - For 2 ops: scheme 0 = 100 + 20 = 120 < scheme 1 = 160 -> picks scheme 0,
  //   charging activation exactly once!
  auto build = [](int numOps) {
    PartitionProblem p;
    p.numSchemes = 2;
    p.schemeNames = {"s0", "s1"};
    p.latencyWeight = 0.0;
    p.bandwidthWeight = 1.0;
    p.activations = {{"act_s0", {100.0, 0.0, 0.0}}};
    Cost conv{50.0, 0.0, 0.0};
    for (int i = 0; i < numOps; ++i) {
      p.values.push_back(makeValue("in" + std::to_string(i), conv, conv));
      p.values.push_back(makeValue("out" + std::to_string(i), conv, conv));
      p.ops.push_back(OpSpec{
          "op" + std::to_string(i),
          {2 * i},
          {2 * i + 1},
          {
              {"s0", {kSS}, {kSS}, {10.0, 0.0, 0.0}, /*activationIds=*/{0}},
              {"s1", {kGC}, {kGC}, {80.0, 0.0, 0.0}, /*activationIds=*/{}},
          },
      });
    }
    return p;
  };

  PartitionSolution sol1 = solvePartitionProblem(build(1));
  ASSERT_TRUE(sol1.feasible);
  EXPECT_EQ(sol1.opCandidate[0], 1);
  EXPECT_TRUE(sol1.triggeredActivations.empty());
  EXPECT_DOUBLE_EQ(sol1.totalBandwidth, 80.0);

  PartitionSolution sol2 = solvePartitionProblem(build(2));
  ASSERT_TRUE(sol2.feasible);
  EXPECT_EQ(sol2.opCandidate[0], 0);
  EXPECT_EQ(sol2.opCandidate[1], 0);
  ASSERT_EQ(sol2.triggeredActivations.size(), 1u);
  EXPECT_EQ(sol2.triggeredActivations[0], 0);
  EXPECT_DOUBLE_EQ(sol2.totalBandwidth, 120.0);
}

TEST(MPCPartitionSolverTest, AdditiveComputeCombinesWithCriticalPathMakespan) {
  // Two parallel ops each with (bw=0, latency=10, compute=5):
  // Critical-path makespan is max(10, 10) = 10, while additive compute is
  // 5 + 5 = 10, giving totalLatency = 20.
  PartitionProblem p;
  p.numSchemes = 1;
  p.schemeNames = {"s0"};
  p.latencyWeight = 1.0;
  p.bandwidthWeight = 0.0;
  p.values = {ValueSpec{"a"}, ValueSpec{"b"}, ValueSpec{"r0"}, ValueSpec{"r1"}};
  p.ops = {
      OpSpec{"op0", {0}, {2}, {{"s0", {0}, {0}, {0.0, 10.0, 5.0}}}},
      OpSpec{"op1", {1}, {3}, {{"s0", {0}, {0}, {0.0, 10.0, 5.0}}}},
  };

  PartitionSolution sol = solvePartitionProblem(p);
  ASSERT_TRUE(sol.feasible);
  EXPECT_DOUBLE_EQ(sol.totalMakespan, 10.0);
  EXPECT_DOUBLE_EQ(sol.totalCompute, 10.0);
  EXPECT_DOUBLE_EQ(sol.totalLatency, 20.0);
  EXPECT_DOUBLE_EQ(sol.objectiveValue, 20.0);
}

}  // namespace
}  // namespace mpc
}  // namespace heir
}  // namespace mlir
