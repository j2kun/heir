#ifndef TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_ABY_ABYPARTY_H_
#define TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_ABY_ABYPARTY_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "abycore/circuit/arithmeticcircuits.h"
#include "abycore/circuit/booleancircuits.h"
#include "abycore/sharing/sharing.h"

class ABYParty {
 public:
  explicit ABYParty(e_role pid, const std::string& addr = "127.0.0.1",
                    uint16_t port = 7766, seclvl sec = LT, uint32_t bitlen = 32,
                    uint32_t nthreads = 2, e_mt_gen_alg mg_algo = MT_OT,
                    uint32_t reservegates = 65536,
                    const std::string& abycircdir = "");
  ~ABYParty();

  std::vector<Sharing*>& GetSharings() { return sharings_; }
  void ExecCircuit();
  void Reset();

 private:
  e_role role_;
  uint16_t port_;
  uint32_t bitlen_;
  // Destroy `graph_` (and the shares it owns) before destroying the circuits
  // that those shares reference.
  std::unique_ptr<BooleanCircuit> boolCirc_;
  std::unique_ptr<BooleanCircuit> yaoCirc_;
  std::unique_ptr<ArithmeticCircuit> arithCirc_;
  std::vector<std::unique_ptr<Sharing>> sharingStorage_;
  std::vector<Sharing*> sharings_;
  std::unique_ptr<aby_ref::CircuitGraph> graph_;
};

#endif  // TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_ABY_ABYPARTY_H_
