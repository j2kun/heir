#include "lib/Analysis/MPCPartitionAnalysis/MPCPartitionSolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// Avoid copybara mangling and separate third party includes with a comment.
#include "absl/status/statusor.h"           // from @com_google_absl
#include "ortools/math_opt/cpp/math_opt.h"  // from @com_google_ortools

namespace math_opt = ::operations_research::math_opt;

namespace mlir {
namespace heir {
namespace mpc {

namespace {

struct ValueProducer {
  OpId opId = -1;
  int resultIndex = -1;
  bool isProduced() const { return opId >= 0; }
};

struct LinkedGroup {
  std::vector<ValueId> members;
  std::vector<bool> allowedSchemes;
};

std::string schemeLabel(const PartitionProblem& problem, SchemeId scheme) {
  if (scheme >= 0 && static_cast<size_t>(scheme) < problem.schemeNames.size() &&
      !problem.schemeNames[scheme].empty()) {
    return problem.schemeNames[scheme];
  }
  return "s" + std::to_string(scheme);
}

std::string valueLabel(const PartitionProblem& problem, ValueId valueId) {
  if (!problem.values[valueId].name.empty()) {
    return problem.values[valueId].name + "_v" + std::to_string(valueId);
  }
  return "v" + std::to_string(valueId);
}

std::string opLabel(const PartitionProblem& problem, OpId opId) {
  if (!problem.ops[opId].name.empty()) {
    return problem.ops[opId].name + "_op" + std::to_string(opId);
  }
  return "op" + std::to_string(opId);
}

PartitionSolution makeInfeasible(std::string message) {
  PartitionSolution sol;
  sol.feasible = false;
  sol.optimal = false;
  sol.statusMessage = std::move(message);
  return sol;
}

// Validates problem structure, populates `producers`, conversion tables,
// non-produced value groups (`groups` / `groupOfValue`), and a unified
// topological ordering of value and op nodes (`topoNodes`, where `0..numValues`
// are values and `numValues..numValues+numOps` are ops).
std::optional<std::string> validateAndIndex(
    const PartitionProblem& problem, std::vector<ValueProducer>& producers,
    std::vector<std::map<std::pair<SchemeId, SchemeId>, const ConversionSpec*>>&
        convTables,
    std::vector<LinkedGroup>& groups, std::vector<int>& groupOfValue,
    std::vector<int>& topoNodes) {
  if (problem.numSchemes <= 0) {
    return "numSchemes must be positive";
  }
  if (!std::isfinite(problem.latencyWeight) || problem.latencyWeight < 0.0) {
    return "latencyWeight must be finite and non-negative";
  }
  if (!std::isfinite(problem.bandwidthWeight) ||
      problem.bandwidthWeight < 0.0) {
    return "bandwidthWeight must be finite and non-negative";
  }

  const int numValues = static_cast<int>(problem.values.size());
  const int numOps = static_cast<int>(problem.ops.size());
  const int numActivations = static_cast<int>(problem.activations.size());
  producers.assign(numValues, {});
  convTables.assign(numValues, {});

  auto validScheme = [&](SchemeId s) {
    return s >= 0 && s < problem.numSchemes;
  };
  auto validValue = [&](ValueId v) { return v >= 0 && v < numValues; };
  auto validActivation = [&](int a) { return a >= 0 && a < numActivations; };
  auto validCost = [&](const Cost& c) {
    return std::isfinite(c.bandwidth) && c.bandwidth >= 0.0 &&
           std::isfinite(c.latency) && c.latency >= 0.0 &&
           std::isfinite(c.compute) && c.compute >= 0.0;
  };

  for (int a = 0; a < numActivations; ++a) {
    if (!validCost(problem.activations[a].cost)) {
      return "invalid activation cost on activation " + std::to_string(a);
    }
  }

  for (ValueId v = 0; v < numValues; ++v) {
    const ValueSpec& spec = problem.values[v];
    for (SchemeId s : spec.allowedInputSchemes) {
      if (!validScheme(s)) {
        return "invalid allowedInputScheme on value " + std::to_string(v);
      }
    }
    if (spec.requiredOutputScheme.has_value() &&
        !validScheme(*spec.requiredOutputScheme)) {
      return "invalid requiredOutputScheme on value " + std::to_string(v);
    }
    for (const ConversionSpec& conv : spec.conversions) {
      if (!validScheme(conv.fromScheme) || !validScheme(conv.toScheme) ||
          conv.fromScheme == conv.toScheme) {
        return "invalid conversion scheme pair on value " + std::to_string(v);
      }
      if (!validCost(conv.cost)) {
        return "invalid conversion cost on value " + std::to_string(v);
      }
      for (int a : conv.activationIds) {
        if (!validActivation(a)) {
          return "invalid activationId on conversion of value " +
                 std::to_string(v);
        }
      }
      auto [it, inserted] = convTables[v].emplace(
          std::make_pair(conv.fromScheme, conv.toScheme), &conv);
      if (!inserted) {
        return "duplicate conversion spec on value " + std::to_string(v);
      }
    }
  }

  for (OpId i = 0; i < numOps; ++i) {
    const OpSpec& op = problem.ops[i];
    if (op.candidates.empty()) {
      return "op " + std::to_string(i) + " has no candidate implementations";
    }
    for (ValueId v : op.operands) {
      if (!validValue(v)) {
        return "op " + std::to_string(i) + " references invalid operand value";
      }
    }
    for (int r = 0; r < static_cast<int>(op.results.size()); ++r) {
      ValueId v = op.results[r];
      if (!validValue(v)) {
        return "op " + std::to_string(i) + " references invalid result value";
      }
      if (producers[v].isProduced()) {
        return "value " + std::to_string(v) +
               " is produced by more than one op";
      }
      producers[v] = {i, r};
    }
    for (size_t k = 0; k < op.candidates.size(); ++k) {
      const CandidateSpec& cand = op.candidates[k];
      if (cand.operandSchemes.size() != op.operands.size()) {
        return "candidate operandSchemes size mismatch on op " +
               std::to_string(i);
      }
      if (cand.resultSchemes.size() != op.results.size()) {
        return "candidate resultSchemes size mismatch on op " +
               std::to_string(i);
      }
      for (SchemeId s : cand.operandSchemes) {
        if (!validScheme(s)) {
          return "invalid candidate operand scheme on op " + std::to_string(i);
        }
      }
      for (SchemeId s : cand.resultSchemes) {
        if (!validScheme(s)) {
          return "invalid candidate result scheme on op " + std::to_string(i);
        }
      }
      if (!validCost(cand.cost)) {
        return "invalid candidate cost on op " + std::to_string(i);
      }
      for (int a : cand.activationIds) {
        if (!validActivation(a)) {
          return "invalid activationId on candidate of op " + std::to_string(i);
        }
      }
    }
  }

  // Validate and build linked native-scheme groups for non-produced values.
  groups.clear();
  groupOfValue.assign(numValues, -1);

  auto intersectAllowed = [&](std::vector<bool>& allowed,
                              const std::vector<SchemeId>& specAllowed) {
    if (specAllowed.empty()) return;
    std::vector<bool> mask(problem.numSchemes, false);
    for (SchemeId s : specAllowed) mask[s] = true;
    for (SchemeId s = 0; s < problem.numSchemes; ++s) {
      allowed[s] = allowed[s] && mask[s];
    }
  };

  for (size_t gi = 0; gi < problem.linkedValueGroups.size(); ++gi) {
    const auto& rawGroup = problem.linkedValueGroups[gi];
    if (rawGroup.empty()) {
      return "linkedValueGroup " + std::to_string(gi) + " is empty";
    }
    LinkedGroup group;
    group.allowedSchemes.assign(problem.numSchemes, true);
    int groupIdx = static_cast<int>(groups.size());
    for (ValueId v : rawGroup) {
      if (!validValue(v)) {
        return "linkedValueGroup " + std::to_string(gi) +
               " references invalid value " + std::to_string(v);
      }
      if (producers[v].isProduced()) {
        return "linkedValueGroup " + std::to_string(gi) +
               " contains produced value " + std::to_string(v);
      }
      if (groupOfValue[v] != -1) {
        return "value " + std::to_string(v) +
               " appears in more than one linkedValueGroup";
      }
      groupOfValue[v] = groupIdx;
      group.members.push_back(v);
      intersectAllowed(group.allowedSchemes,
                       problem.values[v].allowedInputSchemes);
    }
    if (std::none_of(group.allowedSchemes.begin(), group.allowedSchemes.end(),
                     [](bool ok) { return ok; })) {
      return "linkedValueGroup " + std::to_string(gi) +
             " has no common allowed scheme";
    }
    groups.push_back(std::move(group));
  }

  // Every remaining non-produced value forms a singleton group.
  for (ValueId v = 0; v < numValues; ++v) {
    if (producers[v].isProduced() || groupOfValue[v] != -1) continue;
    LinkedGroup group;
    group.members.push_back(v);
    group.allowedSchemes.assign(problem.numSchemes, true);
    intersectAllowed(group.allowedSchemes,
                     problem.values[v].allowedInputSchemes);
    groupOfValue[v] = static_cast<int>(groups.size());
    groups.push_back(std::move(group));
  }

  // Validate forwarding edges.
  for (size_t ei = 0; ei < problem.forwardEdges.size(); ++ei) {
    const ForwardEdge& edge = problem.forwardEdges[ei];
    if (!validValue(edge.source) || !validValue(edge.target)) {
      return "forwardEdge " + std::to_string(ei) + " references invalid value";
    }
    if (producers[edge.target].isProduced()) {
      return "forwardEdge " + std::to_string(ei) +
             " targets a produced op result " + std::to_string(edge.target);
    }
  }

  // Unified topological sort over value nodes (0..numValues-1) and op nodes
  // (numValues..numValues+numOps-1) via Kahn's algorithm.
  const int numNodes = numValues + numOps;
  std::vector<std::set<int>> adj(numNodes);
  std::vector<int> inDegree(numNodes, 0);
  auto addEdge = [&](int u, int v) {
    if (adj[u].insert(v).second) ++inDegree[v];
  };

  for (OpId i = 0; i < numOps; ++i) {
    int opNode = numValues + i;
    for (ValueId v : problem.ops[i].operands) addEdge(v, opNode);
    for (ValueId v : problem.ops[i].results) addEdge(opNode, v);
  }
  for (const ForwardEdge& edge : problem.forwardEdges) {
    if (!edge.isAcyclicDependency) continue;
    if (groupOfValue[edge.source] != -1 &&
        groupOfValue[edge.source] == groupOfValue[edge.target]) {
      continue;
    }
    addEdge(edge.source, edge.target);
  }

  std::queue<int> ready;
  for (int n = 0; n < numNodes; ++n) {
    if (inDegree[n] == 0) ready.push(n);
  }
  topoNodes.clear();
  topoNodes.reserve(numNodes);
  while (!ready.empty()) {
    int cur = ready.front();
    ready.pop();
    topoNodes.push_back(cur);
    for (int next : adj[cur]) {
      if (--inDegree[next] == 0) ready.push(next);
    }
  }
  if (static_cast<int>(topoNodes.size()) != numNodes) {
    return "operation graph contains a cycle";
  }

  return std::nullopt;
}

// Estimates the smallest strictly positive weighted cost increment in the
// problem so that deterministic tie-breaking never outweighs a genuine cost
// difference.
double estimateMinCostStep(const PartitionProblem& problem) {
  double minPositive = std::numeric_limits<double>::infinity();
  auto consider = [&](double value) {
    if (value > 1e-9 && value < minPositive) minPositive = value;
  };

  for (const OpSpec& op : problem.ops) {
    for (size_t k = 0; k < op.candidates.size(); ++k) {
      double bwA = problem.bandwidthWeight * op.candidates[k].cost.bandwidth;
      double latA = problem.latencyWeight * (op.candidates[k].cost.latency +
                                             op.candidates[k].cost.compute);
      consider(bwA);
      consider(latA);
      consider(bwA + latA);
      for (size_t k2 = k + 1; k2 < op.candidates.size(); ++k2) {
        double bwB = problem.bandwidthWeight * op.candidates[k2].cost.bandwidth;
        double latB = problem.latencyWeight * (op.candidates[k2].cost.latency +
                                               op.candidates[k2].cost.compute);
        consider(std::abs(bwA - bwB));
        consider(std::abs(latA - latB));
        consider(std::abs((bwA + latA) - (bwB + latB)));
      }
    }
  }
  for (const ValueSpec& val : problem.values) {
    for (const ConversionSpec& conv : val.conversions) {
      double bw = problem.bandwidthWeight * conv.cost.bandwidth;
      double lat =
          problem.latencyWeight * (conv.cost.latency + conv.cost.compute);
      consider(bw);
      consider(lat);
      consider(bw + lat);
    }
  }
  for (const ActivationSpec& act : problem.activations) {
    double bw = problem.bandwidthWeight * act.cost.bandwidth;
    double lat = problem.latencyWeight * (act.cost.latency + act.cost.compute);
    consider(bw);
    consider(lat);
    consider(bw + lat);
  }

  return std::isinf(minPositive) ? 1.0 : minPositive;
}

}  // namespace

PartitionSolution solvePartitionProblem(const PartitionProblem& problem,
                                        std::string* debugModelOut) {
  std::vector<ValueProducer> producers;
  std::vector<std::map<std::pair<SchemeId, SchemeId>, const ConversionSpec*>>
      convTables;
  std::vector<LinkedGroup> groups;
  std::vector<int> groupOfValue;
  std::vector<int> topoNodes;
  if (auto err = validateAndIndex(problem, producers, convTables, groups,
                                  groupOfValue, topoNodes)) {
    return makeInfeasible(*err);
  }

  const int numSchemes = problem.numSchemes;
  const int numValues = static_cast<int>(problem.values.size());
  const int numOps = static_cast<int>(problem.ops.size());
  const int numGroups = static_cast<int>(groups.size());
  const int numActivations = static_cast<int>(problem.activations.size());

  math_opt::Model model("MPCPartitionSolver");

  // 1. Candidate selection variables c[i][k] in {0, 1}, sum_k c[i][k] == 1.
  std::vector<std::vector<math_opt::Variable>> candVars(numOps);
  for (OpId i = 0; i < numOps; ++i) {
    const OpSpec& op = problem.ops[i];
    std::string oName = opLabel(problem, i);
    candVars[i].reserve(op.candidates.size());
    math_opt::LinearExpression sumCand;
    for (size_t k = 0; k < op.candidates.size(); ++k) {
      std::string cName =
          "cand_" + oName + "_" +
          (op.candidates[k].name.empty() ? std::to_string(k)
                                         : op.candidates[k].name);
      auto var = model.AddBinaryVariable(cName);
      candVars[i].push_back(var);
      sumCand += var;
    }
    model.AddLinearConstraint(sumCand == 1, "one_cand_" + oName);
  }

  // 2. Native scheme indicators x[v][s] in {0, 1}.
  // Non-produced values in the same LinkedGroup share one scheme variable
  // groupSchemeVars[g][s]; op results sum the producer's candidates outputting
  // scheme s at that result slot.
  std::vector<std::vector<math_opt::Variable>> groupSchemeVars(numGroups);
  for (int g = 0; g < numGroups; ++g) {
    std::string gName = groups[g].members.size() == 1
                            ? valueLabel(problem, groups[g].members[0])
                            : "grp" + std::to_string(g) + "_" +
                                  valueLabel(problem, groups[g].members[0]);
    groupSchemeVars[g].reserve(numSchemes);
    math_opt::LinearExpression sumSchemes;
    for (SchemeId s = 0; s < numSchemes; ++s) {
      double ub = groups[g].allowedSchemes[s] ? 1.0 : 0.0;
      auto var = model.AddIntegerVariable(
          0.0, ub, "in_" + gName + "_" + schemeLabel(problem, s));
      groupSchemeVars[g].push_back(var);
      sumSchemes += var;
    }
    model.AddLinearConstraint(sumSchemes == 1, "one_scheme_" + gName);
  }

  std::vector<std::vector<math_opt::LinearExpression>> nativeExpr(
      numValues, std::vector<math_opt::LinearExpression>(numSchemes));
  for (ValueId v = 0; v < numValues; ++v) {
    if (!producers[v].isProduced()) {
      int g = groupOfValue[v];
      for (SchemeId s = 0; s < numSchemes; ++s) {
        nativeExpr[v][s] = groupSchemeVars[g][s];
      }
    } else {
      OpId prodOp = producers[v].opId;
      int resIdx = producers[v].resultIndex;
      const OpSpec& op = problem.ops[prodOp];
      for (size_t k = 0; k < op.candidates.size(); ++k) {
        SchemeId s = op.candidates[k].resultSchemes[resIdx];
        nativeExpr[v][s] += candVars[prodOp][k];
      }
    }
  }

  // 3. Per-consumer op demand groups: for each (op j, value v, scheme s'),
  // collect the candidates of op j that require value v in scheme s'.
  struct ConsumerUse {
    OpId opId;
    math_opt::LinearExpression expr;
    bool coversAllCandidates = false;
  };
  std::vector<std::vector<std::vector<ConsumerUse>>> consumersOf(
      numValues, std::vector<std::vector<ConsumerUse>>(numSchemes));

  for (OpId j = 0; j < numOps; ++j) {
    const OpSpec& op = problem.ops[j];
    std::map<std::pair<ValueId, SchemeId>, std::vector<size_t>> groupedCands;
    for (size_t k = 0; k < op.candidates.size(); ++k) {
      std::set<std::pair<ValueId, SchemeId>> seen;
      for (size_t m = 0; m < op.operands.size(); ++m) {
        seen.emplace(op.operands[m], op.candidates[k].operandSchemes[m]);
      }
      for (const auto& pair : seen) {
        groupedCands[pair].push_back(k);
      }
    }
    for (const auto& [valScheme, candIndices] : groupedCands) {
      math_opt::LinearExpression expr;
      for (size_t k : candIndices) {
        expr += candVars[j][k];
      }
      bool allCands = (candIndices.size() == op.candidates.size());
      consumersOf[valScheme.first][valScheme.second].push_back(
          {j, std::move(expr), allCands});
    }
  }

  // Collect deduplicated forwarding demand sources: if ForwardEdge(src, dst)
  // exists and src is not in dst's group, then for every scheme s allowed for
  // dst's group g, need[src, s] >= groupSchemeVars[g][s].
  std::vector<std::set<int>> forwardTargetGroupsOf(numValues);
  for (const ForwardEdge& edge : problem.forwardEdges) {
    int dstGroup = groupOfValue[edge.target];
    if (groupOfValue[edge.source] == dstGroup) continue;
    forwardTargetGroupsOf[edge.source].insert(dstGroup);
  }

  // 4. Demand variables need[v][s'] and shared conversion variables
  // conv[v][s][s'] (for s != s').
  std::vector<std::vector<std::optional<math_opt::Variable>>> needVars(
      numValues, std::vector<std::optional<math_opt::Variable>>(numSchemes));
  std::map<std::tuple<ValueId, SchemeId, SchemeId>, math_opt::Variable>
      convVars;

  math_opt::LinearExpression bandwidthExpr;
  math_opt::LinearExpression computeExpr;
  std::vector<std::vector<math_opt::Variable>> activationTriggers(
      numActivations);
  for (OpId i = 0; i < numOps; ++i) {
    const OpSpec& op = problem.ops[i];
    for (size_t k = 0; k < op.candidates.size(); ++k) {
      if (op.candidates[k].cost.bandwidth != 0.0) {
        bandwidthExpr += op.candidates[k].cost.bandwidth * candVars[i][k];
      }
      if (op.candidates[k].cost.compute != 0.0) {
        computeExpr += op.candidates[k].cost.compute * candVars[i][k];
      }
      std::set<int> seenAct(op.candidates[k].activationIds.begin(),
                            op.candidates[k].activationIds.end());
      for (int a : seenAct) {
        activationTriggers[a].push_back(candVars[i][k]);
      }
    }
  }

  for (ValueId v = 0; v < numValues; ++v) {
    std::string vName = valueLabel(problem, v);
    for (SchemeId dst = 0; dst < numSchemes; ++dst) {
      bool pinnedOut = problem.values[v].requiredOutputScheme.has_value() &&
                       *problem.values[v].requiredOutputScheme == dst;
      const auto& uses = consumersOf[v][dst];
      std::vector<int> fwdGroups;
      for (int g : forwardTargetGroupsOf[v]) {
        if (groups[g].allowedSchemes[dst]) fwdGroups.push_back(g);
      }
      if (!pinnedOut && uses.empty() && fwdGroups.empty()) continue;

      std::string dstName = schemeLabel(problem, dst);
      auto needVar = model.AddBinaryVariable("need_" + vName + "_" + dstName);
      needVars[v][dst] = needVar;

      if (pinnedOut) {
        model.AddLinearConstraint(needVar == 1,
                                  "pin_out_" + vName + "_" + dstName);
      } else {
        math_opt::LinearExpression sumUses;
        for (const ConsumerUse& use : uses) {
          model.AddLinearConstraint(needVar >= use.expr,
                                    "need_lb_" + vName + "_" + dstName + "_" +
                                        opLabel(problem, use.opId));
          sumUses += use.expr;
        }
        for (int g : fwdGroups) {
          model.AddLinearConstraint(
              needVar >= groupSchemeVars[g][dst],
              "need_fwd_" + vName + "_" + dstName + "_g" + std::to_string(g));
          sumUses += groupSchemeVars[g][dst];
        }
        model.AddLinearConstraint(needVar <= sumUses,
                                  "need_ub_" + vName + "_" + dstName);
      }

      for (SchemeId src = 0; src < numSchemes; ++src) {
        if (src == dst) continue;
        std::string srcName = schemeLabel(problem, src);
        auto it = convTables[v].find({src, dst});
        if (it == convTables[v].end()) {
          model.AddLinearConstraint(
              nativeExpr[v][src] + needVar <= 1,
              "forbid_conv_" + vName + "_" + srcName + "_to_" + dstName);
          continue;
        }

        auto convVar = model.AddBinaryVariable("conv_" + vName + "_" + srcName +
                                               "_to_" + dstName);
        convVars.emplace(std::make_tuple(v, src, dst), convVar);
        model.AddLinearConstraint(
            convVar >= nativeExpr[v][src] + needVar - 1,
            "conv_lb_" + vName + "_" + srcName + "_to_" + dstName);
        model.AddLinearConstraint(
            convVar <= nativeExpr[v][src],
            "conv_ub_src_" + vName + "_" + srcName + "_to_" + dstName);
        model.AddLinearConstraint(
            convVar <= needVar,
            "conv_ub_dst_" + vName + "_" + srcName + "_to_" + dstName);

        if (it->second->cost.bandwidth != 0.0) {
          bandwidthExpr += it->second->cost.bandwidth * convVar;
        }
        if (it->second->cost.compute != 0.0) {
          computeExpr += it->second->cost.compute * convVar;
        }
        std::set<int> seenAct(it->second->activationIds.begin(),
                              it->second->activationIds.end());
        for (int a : seenAct) {
          activationTriggers[a].push_back(convVar);
        }
      }
    }
  }

  // 4b. Fixed one-time protocol activation indicators act[a] in {0, 1}.
  for (int a = 0; a < numActivations; ++a) {
    if (activationTriggers[a].empty()) continue;
    const ActivationSpec& act = problem.activations[a];
    std::string aName =
        act.name.empty() ? ("act_" + std::to_string(a)) : ("act_" + act.name);
    auto actVar = model.AddBinaryVariable(aName);
    math_opt::LinearExpression sumTriggers;
    for (size_t t = 0; t < activationTriggers[a].size(); ++t) {
      model.AddLinearConstraint(actVar >= activationTriggers[a][t],
                                aName + "_lb_" + std::to_string(t));
      sumTriggers += activationTriggers[a][t];
    }
    model.AddLinearConstraint(actVar <= sumTriggers, aName + "_ub");
    if (act.cost.bandwidth != 0.0) {
      bandwidthExpr += act.cost.bandwidth * actVar;
    }
    double actTime = act.cost.compute + act.cost.latency;
    if (actTime != 0.0) {
      computeExpr += actTime * actVar;
    }
  }

  // 5. Critical-path latency (makespan) constraints when latencyWeight > 0.
  double maxMakespan = 0.0;
  for (OpId i = 0; i < numOps; ++i) {
    double maxOpLat = 0.0;
    for (const CandidateSpec& cand : problem.ops[i].candidates) {
      maxOpLat = std::max(maxOpLat, cand.cost.latency);
    }
    maxMakespan += maxOpLat;
  }
  for (ValueId v = 0; v < numValues; ++v) {
    double maxConvLat = 0.0;
    for (const ConversionSpec& conv : problem.values[v].conversions) {
      maxConvLat = std::max(maxConvLat, conv.cost.latency);
    }
    maxMakespan += maxConvLat;
  }

  std::optional<math_opt::Variable> makespanVar;
  if (problem.latencyWeight > 0.0 && maxMakespan > 0.0) {
    const double bigM = maxMakespan + std::max(1.0, maxMakespan * 1e-6);
    makespanVar = model.AddContinuousVariable(0.0, bigM, "makespan");

    std::vector<math_opt::Variable> startVars;
    std::vector<math_opt::Variable> endVars;
    startVars.reserve(numOps);
    endVars.reserve(numOps);

    for (OpId i = 0; i < numOps; ++i) {
      std::string oName = opLabel(problem, i);
      auto startVar = model.AddContinuousVariable(0.0, bigM, "start_" + oName);
      auto endVar = model.AddContinuousVariable(0.0, bigM, "end_" + oName);
      startVars.push_back(startVar);
      endVars.push_back(endVar);

      math_opt::LinearExpression opLatency;
      for (size_t k = 0; k < problem.ops[i].candidates.size(); ++k) {
        if (problem.ops[i].candidates[k].cost.latency != 0.0) {
          opLatency +=
              problem.ops[i].candidates[k].cost.latency * candVars[i][k];
        }
      }
      model.AddLinearConstraint(endVar == startVar + opLatency, "dur_" + oName);
      model.AddLinearConstraint(*makespanVar >= endVar, "makespan_" + oName);
    }

    // Non-produced values with incoming acyclic ForwardEdges get a continuous
    // nativeReady variable; true top-level inputs stay at 0.
    std::vector<bool> hasIncomingAcyclicFwd(numValues, false);
    for (const ForwardEdge& edge : problem.forwardEdges) {
      if (!edge.isAcyclicDependency) continue;
      if (groupOfValue[edge.source] == groupOfValue[edge.target]) continue;
      hasIncomingAcyclicFwd[edge.target] = true;
    }

    std::vector<std::optional<math_opt::Variable>> valNativeReadyVars(
        numValues);
    for (ValueId v = 0; v < numValues; ++v) {
      if (!producers[v].isProduced() && hasIncomingAcyclicFwd[v]) {
        auto var = model.AddContinuousVariable(
            0.0, bigM, "nat_ready_" + valueLabel(problem, v));
        valNativeReadyVars[v] = var;
        model.AddLinearConstraint(*makespanVar >= var,
                                  "makespan_val_" + valueLabel(problem, v));
      }
    }

    std::vector<std::vector<std::optional<math_opt::Variable>>> readyVars(
        numValues, std::vector<std::optional<math_opt::Variable>>(numSchemes));

    for (ValueId v = 0; v < numValues; ++v) {
      std::string vName = valueLabel(problem, v);
      math_opt::LinearExpression nativeReady;
      if (producers[v].isProduced()) {
        nativeReady = endVars[producers[v].opId];
      } else if (valNativeReadyVars[v].has_value()) {
        nativeReady = *valNativeReadyVars[v];
      }
      for (SchemeId dst = 0; dst < numSchemes; ++dst) {
        if (!needVars[v][dst].has_value()) continue;
        std::string dstName = schemeLabel(problem, dst);
        auto readyVar = model.AddContinuousVariable(
            0.0, bigM, "ready_" + vName + "_" + dstName);
        readyVars[v][dst] = readyVar;

        math_opt::LinearExpression convDelay;
        for (SchemeId src = 0; src < numSchemes; ++src) {
          if (src == dst) continue;
          auto convIt = convVars.find(std::make_tuple(v, src, dst));
          if (convIt == convVars.end()) continue;
          double lat = convTables[v].at({src, dst})->cost.latency;
          if (lat != 0.0) {
            convDelay += lat * convIt->second;
          }
        }
        model.AddLinearConstraint(readyVar >= nativeReady + convDelay,
                                  "ready_def_" + vName + "_" + dstName);

        if (problem.values[v].requiredOutputScheme.has_value() &&
            *problem.values[v].requiredOutputScheme == dst) {
          model.AddLinearConstraint(*makespanVar >= readyVar,
                                    "makespan_out_" + vName + "_" + dstName);
        }

        for (const ConsumerUse& use : consumersOf[v][dst]) {
          std::string cName = "dep_" + vName + "_" + dstName + "_to_" +
                              opLabel(problem, use.opId);
          if (use.coversAllCandidates) {
            model.AddLinearConstraint(startVars[use.opId] >= readyVar, cName);
          } else {
            model.AddLinearConstraint(
                startVars[use.opId] >= readyVar - bigM * (1 - use.expr), cName);
          }
        }
      }
    }

    // Forwarding edge latency dependencies.
    for (size_t ei = 0; ei < problem.forwardEdges.size(); ++ei) {
      const ForwardEdge& edge = problem.forwardEdges[ei];
      int dstGroup = groupOfValue[edge.target];
      if (groupOfValue[edge.source] == dstGroup) continue;
      for (SchemeId s = 0; s < numSchemes; ++s) {
        if (!groups[dstGroup].allowedSchemes[s]) continue;
        if (!readyVars[edge.source][s].has_value()) continue;
        std::string cName =
            "fwd_lat_" + std::to_string(ei) + "_" + schemeLabel(problem, s);
        if (edge.isAcyclicDependency) {
          model.AddLinearConstraint(
              *valNativeReadyVars[edge.target] >=
                  *readyVars[edge.source][s] -
                      bigM * (1 - groupSchemeVars[dstGroup][s]),
              cName);
        } else {
          // Backedge: do not feed back into target's start time, but still
          // include any backedge conversion delay in total makespan.
          model.AddLinearConstraint(
              *makespanVar >= *readyVars[edge.source][s] -
                                  bigM * (1 - groupSchemeVars[dstGroup][s]),
              cName);
        }
      }
    }
  }

  // 6. Objective: latencyWeight * (makespan + compute) + bandwidthWeight * B
  // + tiny tie-breaker.
  math_opt::LinearExpression objective;
  if (problem.latencyWeight > 0.0) {
    if (makespanVar.has_value()) {
      objective += problem.latencyWeight * (*makespanVar);
    }
    objective += problem.latencyWeight * computeExpr;
  }
  if (problem.bandwidthWeight > 0.0) {
    objective += problem.bandwidthWeight * bandwidthExpr;
  }

  math_opt::LinearExpression tieBreak;
  double maxTieBreak = 0.0;
  for (const auto& [key, convVar] : convVars) {
    tieBreak += convVar;
    maxTieBreak += 1.0;
  }
  for (int g = 0; g < numGroups; ++g) {
    for (SchemeId s = 1; s < numSchemes; ++s) {
      tieBreak += static_cast<double>(s) * groupSchemeVars[g][s];
    }
    maxTieBreak += static_cast<double>(numSchemes - 1);
  }
  for (OpId i = 0; i < numOps; ++i) {
    for (size_t k = 1; k < candVars[i].size(); ++k) {
      tieBreak += static_cast<double>(k) * candVars[i][k];
    }
    maxTieBreak += static_cast<double>(candVars[i].size() - 1);
  }
  if (maxTieBreak > 0.0) {
    double minStep = estimateMinCostStep(problem);
    double tieWeight = std::min(1e-4, 0.01 * minStep / maxTieBreak);
    objective += tieWeight * tieBreak;
  }

  model.Minimize(objective);

  if (debugModelOut != nullptr) {
    std::ostringstream oss;
    oss << model;
    *debugModelOut = oss.str();
  }

  math_opt::SolveArguments solveArgs;
  solveArgs.parameters.relative_gap_tolerance = 0.0;

  const absl::StatusOr<math_opt::SolveResult> status =
      math_opt::Solve(model, math_opt::SolverType::kGscip, solveArgs);
  if (!status.ok()) {
    return makeInfeasible("MathOpt solver error: " +
                          std::string(status.status().message()));
  }

  const math_opt::SolveResult& result = status.value();
  bool isOptimal =
      (result.termination.reason == math_opt::TerminationReason::kOptimal);
  bool isFeasible = isOptimal || (result.termination.reason ==
                                  math_opt::TerminationReason::kFeasible);
  if (!isFeasible) {
    return makeInfeasible(
        "Problem infeasible or unsolved (termination code " +
        std::to_string(static_cast<int>(result.termination.reason)) + ")");
  }

  // 7. Decode solution and recompute exact bandwidth, schedule, and makespan.
  const auto& varMap = result.variable_values();
  PartitionSolution sol;
  sol.feasible = true;
  sol.optimal = isOptimal;
  sol.statusMessage = isOptimal ? "optimal" : "feasible";
  sol.opCandidate.assign(numOps, -1);
  sol.valueNativeScheme.assign(numValues, -1);
  sol.valueConversions.assign(numValues, {});

  for (OpId i = 0; i < numOps; ++i) {
    int bestK = 0;
    double bestVal = varMap.at(candVars[i][0]);
    for (size_t k = 1; k < candVars[i].size(); ++k) {
      double val = varMap.at(candVars[i][k]);
      if (val > bestVal) {
        bestVal = val;
        bestK = static_cast<int>(k);
      }
    }
    sol.opCandidate[i] = bestK;
  }

  std::vector<SchemeId> groupScheme(numGroups, -1);
  for (int g = 0; g < numGroups; ++g) {
    SchemeId bestS = 0;
    double bestVal = varMap.at(groupSchemeVars[g][0]);
    for (SchemeId s = 1; s < numSchemes; ++s) {
      double val = varMap.at(groupSchemeVars[g][s]);
      if (val > bestVal) {
        bestVal = val;
        bestS = s;
      }
    }
    groupScheme[g] = bestS;
  }

  for (ValueId v = 0; v < numValues; ++v) {
    if (!producers[v].isProduced()) {
      sol.valueNativeScheme[v] = groupScheme[groupOfValue[v]];
    } else {
      OpId prodOp = producers[v].opId;
      int resIdx = producers[v].resultIndex;
      sol.valueNativeScheme[v] = problem.ops[prodOp]
                                     .candidates[sol.opCandidate[prodOp]]
                                     .resultSchemes[resIdx];
    }
  }

  // Collect exact conversions needed by op operands, forwarding edges, and
  // pinned outputs.
  std::vector<std::set<SchemeId>> convSets(numValues);
  for (OpId j = 0; j < numOps; ++j) {
    const OpSpec& op = problem.ops[j];
    const CandidateSpec& cand = op.candidates[sol.opCandidate[j]];
    for (size_t m = 0; m < op.operands.size(); ++m) {
      ValueId v = op.operands[m];
      SchemeId req = cand.operandSchemes[m];
      if (req != sol.valueNativeScheme[v]) {
        convSets[v].insert(req);
      }
    }
  }
  for (const ForwardEdge& edge : problem.forwardEdges) {
    SchemeId req = sol.valueNativeScheme[edge.target];
    if (req != sol.valueNativeScheme[edge.source]) {
      convSets[edge.source].insert(req);
    }
  }
  for (ValueId v = 0; v < numValues; ++v) {
    if (problem.values[v].requiredOutputScheme.has_value()) {
      SchemeId req = *problem.values[v].requiredOutputScheme;
      if (req != sol.valueNativeScheme[v]) {
        convSets[v].insert(req);
      }
    }
    sol.valueConversions[v].assign(convSets[v].begin(), convSets[v].end());
  }

  // Recompute exact total bandwidth, additive compute, and triggered
  // activations.
  double totalBandwidth = 0.0;
  double totalCompute = 0.0;
  std::set<int> triggeredActSet;
  for (OpId i = 0; i < numOps; ++i) {
    const CandidateSpec& chosen = problem.ops[i].candidates[sol.opCandidate[i]];
    totalBandwidth += chosen.cost.bandwidth;
    totalCompute += chosen.cost.compute;
    triggeredActSet.insert(chosen.activationIds.begin(),
                           chosen.activationIds.end());
  }
  for (ValueId v = 0; v < numValues; ++v) {
    SchemeId src = sol.valueNativeScheme[v];
    for (SchemeId dst : sol.valueConversions[v]) {
      const ConversionSpec* conv = convTables[v].at({src, dst});
      totalBandwidth += conv->cost.bandwidth;
      totalCompute += conv->cost.compute;
      triggeredActSet.insert(conv->activationIds.begin(),
                             conv->activationIds.end());
    }
  }
  sol.triggeredActivations.assign(triggeredActSet.begin(),
                                  triggeredActSet.end());
  for (int a : sol.triggeredActivations) {
    totalBandwidth += problem.activations[a].cost.bandwidth;
    totalCompute += problem.activations[a].cost.compute +
                    problem.activations[a].cost.latency;
  }
  sol.totalBandwidth = totalBandwidth;
  sol.totalCompute = totalCompute;

  // Recompute exact earliest-start schedule and makespan along topological
  // order.
  std::vector<std::vector<ValueId>> incomingAcyclicFwds(numValues);
  for (const ForwardEdge& edge : problem.forwardEdges) {
    if (!edge.isAcyclicDependency) continue;
    if (groupOfValue[edge.source] != -1 &&
        groupOfValue[edge.source] == groupOfValue[edge.target]) {
      continue;
    }
    incomingAcyclicFwds[edge.target].push_back(edge.source);
  }

  std::vector<double> valNativeReady(numValues, 0.0);
  sol.opStartTime.assign(numOps, 0.0);
  sol.opEndTime.assign(numOps, 0.0);
  auto readyTime = [&](ValueId v, SchemeId reqScheme) -> double {
    double base = valNativeReady[v];
    SchemeId src = sol.valueNativeScheme[v];
    if (reqScheme == src) return base;
    return base + convTables[v].at({src, reqScheme})->cost.latency;
  };

  double totalMakespan = 0.0;
  for (int node : topoNodes) {
    if (node < numValues) {
      ValueId v = node;
      if (producers[v].isProduced()) {
        valNativeReady[v] = sol.opEndTime[producers[v].opId];
      } else {
        double ready = 0.0;
        for (ValueId src : incomingAcyclicFwds[v]) {
          ready = std::max(ready, readyTime(src, sol.valueNativeScheme[v]));
        }
        valNativeReady[v] = ready;
      }
      totalMakespan = std::max(totalMakespan, valNativeReady[v]);
      if (problem.values[v].requiredOutputScheme.has_value()) {
        totalMakespan =
            std::max(totalMakespan,
                     readyTime(v, *problem.values[v].requiredOutputScheme));
      }
    } else {
      OpId i = node - numValues;
      const OpSpec& op = problem.ops[i];
      const CandidateSpec& cand = op.candidates[sol.opCandidate[i]];
      double start = 0.0;
      for (size_t m = 0; m < op.operands.size(); ++m) {
        start =
            std::max(start, readyTime(op.operands[m], cand.operandSchemes[m]));
      }
      sol.opStartTime[i] = start;
      sol.opEndTime[i] = start + cand.cost.latency;
      totalMakespan = std::max(totalMakespan, sol.opEndTime[i]);
    }
  }
  for (const ForwardEdge& edge : problem.forwardEdges) {
    if (edge.isAcyclicDependency) continue;
    totalMakespan =
        std::max(totalMakespan,
                 readyTime(edge.source, sol.valueNativeScheme[edge.target]));
  }

  sol.totalMakespan = totalMakespan;
  sol.totalLatency = totalMakespan + totalCompute;
  sol.objectiveValue = problem.latencyWeight * sol.totalLatency +
                       problem.bandwidthWeight * sol.totalBandwidth;
  return sol;
}

}  // namespace mpc
}  // namespace heir
}  // namespace mlir
