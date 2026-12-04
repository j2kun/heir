#include <atomic>
#include <cstdint>
#include <thread>
#include <tuple>
#include <utility>

#include "gtest/gtest.h"  // from @googletest
#include "tests/Examples/mpc/aby/mixed_features_lib.h"

namespace {

uint16_t nextPort() {
  static std::atomic<uint16_t> port{19000};
  return port.fetch_add(1);
}

template <typename ServerFn, typename ClientFn>
auto runTwoParty(uint32_t bitlen, ServerFn&& serverFn, ClientFn&& clientFn) {
  const uint16_t port = nextPort();
  decltype(serverFn(nullptr)) serverRes{};
  decltype(clientFn(nullptr)) clientRes{};

  std::thread st([&] {
    ABYParty party(SERVER, "127.0.0.1", port, LT, bitlen);
    serverRes = serverFn(&party);
  });
  std::thread ct([&] {
    ABYParty party(CLIENT, "127.0.0.1", port, LT, bitlen);
    clientRes = clientFn(&party);
  });
  st.join();
  ct.join();
  return std::make_pair(serverRes, clientRes);
}

TEST(ABYMixedFeaturesTest, ScaledLoopAndBranchServerOnlyReveal) {
  // 4 * (3 * 7 + 5) = 104, revealed only to SERVER (CLIENT gets 0).
  auto [s0, c0] = runTwoParty(
      32,
      [](ABYParty* p) {
        return scaled_loop_and_branch(p, SERVER, 7u, 99999u, true, 4);
      },
      [](ABYParty* p) {
        return scaled_loop_and_branch(p, CLIENT, 88888u, 5u, true, 4);
      });
  EXPECT_EQ(s0, 104u);
  EXPECT_EQ(c0, 0u);

  // `use_loop == false` takes the constant 42 branch.
  auto [s1, c1] = runTwoParty(
      32,
      [](ABYParty* p) {
        return scaled_loop_and_branch(p, SERVER, 7u, 99999u, false, 4);
      },
      [](ABYParty* p) {
        return scaled_loop_and_branch(p, CLIENT, 88888u, 5u, false, 4);
      });
  EXPECT_EQ(s1, 42u);
  EXPECT_EQ(c1, 0u);
}

TEST(ABYMixedFeaturesTest, SignedClampThenSquareWithY2A) {
  // a = -5 (as two's complement uint32_t), b = 3:
  // signed: -5 < 3 is true -> min = -5 -> (-5)^2 = 25.
  uint32_t neg5 = static_cast<uint32_t>(-5);
  auto [s0, c0] = runTwoParty(
      32,
      [&](ABYParty* p) {
        return signed_clamp_then_square(p, SERVER, neg5, 12345u);
      },
      [&](ABYParty* p) {
        return signed_clamp_then_square(p, CLIENT, 54321u, 3u);
      });
  EXPECT_EQ(std::get<0>(s0), 25u);
  EXPECT_EQ(std::get<1>(s0), false);  // flag revealed only to CLIENT
  EXPECT_EQ(std::get<0>(c0), 25u);
  EXPECT_EQ(std::get<1>(c0), true);

  // a = 10, b = -4: signed 10 < -4 is false -> min = -4 -> (-4)^2 = 16.
  uint32_t neg4 = static_cast<uint32_t>(-4);
  auto [s1, c1] = runTwoParty(
      32,
      [&](ABYParty* p) {
        return signed_clamp_then_square(p, SERVER, 10u, 12345u);
      },
      [&](ABYParty* p) {
        return signed_clamp_then_square(p, CLIENT, 54321u, neg4);
      });
  EXPECT_EQ(std::get<0>(s1), 16u);
  EXPECT_EQ(std::get<0>(c1), 16u);
  EXPECT_EQ(std::get<1>(c1), false);
}

TEST(ABYMixedFeaturesTest, DirectY2AFromInputPassesGInGuard) {
  auto [s, c] = runTwoParty(
      32,
      [](ABYParty* p) { return direct_y2a_from_input(p, SERVER, 13u, 999u); },
      [](ABYParty* p) { return direct_y2a_from_input(p, CLIENT, 888u, 17u); });
  EXPECT_EQ(s, 221u);
  EXPECT_EQ(c, 221u);
}

TEST(ABYMixedFeaturesTest, AllComparisonPredicatesI16) {
  auto checkPair = [](uint16_t a, uint16_t b) {
    auto [s, c] = runTwoParty(
        16,
        [&](ABYParty* p) { return all_cmp_preds_i16(p, SERVER, a, 0xAAAAu); },
        [&](ABYParty* p) { return all_cmp_preds_i16(p, CLIENT, 0x5555u, b); });
    ASSERT_EQ(s, c);
    int16_t sa = static_cast<int16_t>(a);
    int16_t sb = static_cast<int16_t>(b);
    auto expected = std::make_tuple(a == b, a != b, a<b, a <= b, a> b, a >= b,
                                    sa<sb, sa <= sb, sa> sb, sa >= sb);
    EXPECT_EQ(s, expected) << "a=" << a << " b=" << b;
  };

  checkPair(0, 0);
  checkPair(5, 10);
  checkPair(10, 5);
  checkPair(static_cast<uint16_t>(-1), 1);  // 0xFFFF vs 1: ugt, slt!
  checkPair(1, static_cast<uint16_t>(-1));
  checkPair(0x8000u, 0x7FFFu);  // INT16_MIN vs INT16_MAX
  checkPair(0x8000u, 0x8000u);
}

TEST(ABYMixedFeaturesTest, YaoArithI16ModularWrapAround) {
  uint16_t a = 60000u;
  uint16_t b = 10000u;
  auto [s, c] = runTwoParty(
      16, [&](ABYParty* p) { return yao_arith_i16(p, SERVER, a, 0x1234u); },
      [&](ABYParty* p) { return yao_arith_i16(p, CLIENT, 0x4321u, b); });
  ASSERT_EQ(s, c);
  EXPECT_EQ(std::get<0>(s), static_cast<uint16_t>(a + b));
  EXPECT_EQ(std::get<1>(s), static_cast<uint16_t>(a - b));
  EXPECT_EQ(std::get<2>(s), static_cast<uint16_t>(a * b));

  // Underflow wrap-around in subtraction: 5 - 12 mod 2^16 = 65529.
  auto [s2, c2] = runTwoParty(
      16, [&](ABYParty* p) { return yao_arith_i16(p, SERVER, 5u, 0u); },
      [&](ABYParty* p) { return yao_arith_i16(p, CLIENT, 0u, 12u); });
  ASSERT_EQ(s2, c2);
  EXPECT_EQ(std::get<0>(s2), 17u);
  EXPECT_EQ(std::get<1>(s2), static_cast<uint16_t>(5u - 12u));
  EXPECT_EQ(std::get<2>(s2), 60u);
}

}  // namespace
