#ifndef TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_SHARING_SHARING_H_
#define TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_SHARING_SHARING_H_

#include <cstdint>
#include <string>

class Circuit;

// Matches upstream ABY's `ENCRYPTO_utils/typedefs.h` and `ABYconstants.h`.
using BOOL = int;
using UGATE_T = uint64_t;

#ifndef FALSE
#define FALSE 0
#endif
#ifndef TRUE
#define TRUE 1
#endif

struct seclvl {
  uint32_t statbits;
  uint32_t symbits;
  uint32_t ifcbits;
};

constexpr seclvl LT = {40, 128, 3072};

enum e_role { SERVER = 0, CLIENT = 1, ALL = 2 };

enum e_sharing {
  S_BOOL = 0,
  S_YAO = 1,
  S_ARITH = 2,
  S_YAO_REV = 3,
  S_SPLUT = 4,
  S_LAST = 5
};

enum e_circuit { C_BOOLEAN = 0, C_ARITHMETIC = 1, C_LAST = 2 };

enum e_mt_gen_alg { MT_OT = 0, MT_PAILLIER = 1, MT_DGK = 2, MT_LAST = 3 };

class Sharing {
 public:
  explicit Sharing(Circuit* circ) : circuit_(circ) {}
  virtual ~Sharing() = default;

  Circuit* GetCircuitBuildRoutine() { return circuit_; }

 private:
  Circuit* circuit_;
};

#endif  // TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_SHARING_SHARING_H_
