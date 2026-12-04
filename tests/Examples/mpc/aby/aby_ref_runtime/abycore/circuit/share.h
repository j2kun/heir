#ifndef TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_SHARE_H_
#define TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_SHARE_H_

#include <cassert>
#include <cstdint>
#include <vector>

#include "abycore/circuit/circuit.h"
#include "abycore/sharing/sharing.h"

class share {
 public:
  share(uint32_t sharelen, Circuit* circ)
      : wires_(sharelen, 0), circ_(circ), maxBitlen_(32) {
    if (circ_ && circ_->GetGraph()) circ_->GetGraph()->registerShare(this);
  }
  share(std::vector<uint32_t> gates, Circuit* circ)
      : wires_(std::move(gates)), circ_(circ), maxBitlen_(32) {
    if (circ_ && circ_->GetGraph()) circ_->GetGraph()->registerShare(this);
  }
  virtual ~share() {
    if (circ_ && circ_->GetGraph()) circ_->GetGraph()->unregisterShare(this);
  }

  std::vector<uint32_t>& get_wires() { return wires_; }
  const std::vector<uint32_t>& get_wires() const { return wires_; }
  uint32_t get_wire_id(uint32_t posid) const { return wires_[posid]; }
  void set_wire_id(uint32_t posid, uint32_t wireid) { wires_[posid] = wireid; }
  uint32_t get_bitlength() const {
    return static_cast<uint32_t>(wires_.size());
  }
  uint32_t get_max_bitlength() const { return maxBitlen_; }
  void set_max_bitlength(uint32_t maxBitlen) { maxBitlen_ = maxBitlen; }
  e_circuit get_circuit_type() const { return circ_->GetCircuitType(); }
  e_sharing get_share_type() const { return circ_->GetContext(); }

  template <class T>
  T get_clear_value() {
    assert(sizeof(T) * 8 >= wires_.size());
    T val = 0;
    T tmpval = 0;
    for (uint32_t i = 0; i < wires_.size(); ++i) {
      circ_->GetOutputGateValueT(wires_[i], tmpval);
      val = static_cast<T>(val + static_cast<T>(tmpval << i));
    }
    return val;
  }

 protected:
  std::vector<uint32_t> wires_;
  Circuit* circ_;
  uint32_t maxBitlen_;
};

class boolshare : public share {
 public:
  boolshare(uint32_t sharelen, Circuit* circ) : share(sharelen, circ) {}
  boolshare(std::vector<uint32_t> gates, Circuit* circ)
      : share(std::move(gates), circ) {}
};

class arithshare : public share {
 public:
  explicit arithshare(Circuit* circ) : share(1, circ) {}
  arithshare(uint32_t sharelen, Circuit* circ) : share(sharelen, circ) {}
  arithshare(std::vector<uint32_t> gates, Circuit* circ)
      : share(std::move(gates), circ) {}
};

#endif  // TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_SHARE_H_
