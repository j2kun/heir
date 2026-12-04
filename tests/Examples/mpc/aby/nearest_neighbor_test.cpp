#include <atomic>
#include <cstdint>
#include <thread>
#include <utility>

#include "gtest/gtest.h"  // from @googletest
#include "tests/Examples/mpc/aby/nearest_neighbor_lib.h"

namespace {

uint16_t nextPort() {
  static std::atomic<uint16_t> port{18000};
  return port.fetch_add(1);
}

std::pair<uint32_t, uint32_t> runNearestNeighbor(uint32_t qx, uint32_t qy,
                                                 uint32_t x0, uint32_t y0,
                                                 uint32_t label0, uint32_t x1,
                                                 uint32_t y1, uint32_t label1) {
  const uint16_t port = nextPort();
  uint32_t serverRes = 0;
  uint32_t clientRes = 0;

  // Each party supplies garbage values (0xDEADBEEF) for the other party's
  // private inputs to verify genuine 2PC input isolation.
  constexpr uint32_t kDummy = 0xDEADBEEFu;

  std::thread serverThread([&] {
    ABYParty party(SERVER, "127.0.0.1", port, LT, 32);
    serverRes = nearest_neighbor(&party, SERVER, qx, qy, kDummy, kDummy, kDummy,
                                 kDummy, kDummy, kDummy);
  });

  std::thread clientThread([&] {
    ABYParty party(CLIENT, "127.0.0.1", port, LT, 32);
    clientRes = nearest_neighbor(&party, CLIENT, kDummy, kDummy, x0, y0, label0,
                                 x1, y1, label1);
  });

  serverThread.join();
  clientThread.join();
  return {serverRes, clientRes};
}

TEST(ABYNearestNeighborTest, PicksCloserPoint) {
  // Query (10, 10); point 0 at (12, 11) (d^2 = 5), point 1 at (20, 30)
  // (d^2 = 500).
  auto [s0, c0] = runNearestNeighbor(10, 10, 12, 11, 101, 20, 30, 202);
  EXPECT_EQ(s0, 101u);
  EXPECT_EQ(c0, 101u);

  // Query (25, 28); point 1 is much closer.
  auto [s1, c1] = runNearestNeighbor(25, 28, 12, 11, 101, 20, 30, 202);
  EXPECT_EQ(s1, 202u);
  EXPECT_EQ(c1, 202u);
}

TEST(ABYNearestNeighborTest, HandlesNegativeDifferencesAndTies) {
  // Coordinates where qx < x0 (subtraction wraps mod 2^32, square stays exact).
  auto [s0, c0] = runNearestNeighbor(5, 5, 10, 10, 7, 100, 100, 9);
  EXPECT_EQ(s0, 7u);
  EXPECT_EQ(c0, 7u);

  // Exact tie (d0 == d1): `ult` is false, so label1 is chosen.
  auto [s1, c1] = runNearestNeighbor(10, 10, 7, 6, 11, 13, 14, 22);
  EXPECT_EQ(s1, 22u);
  EXPECT_EQ(c1, 22u);
}

}  // namespace
