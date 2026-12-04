# Lightweight API-faithful reference implementation of the ABY 2PC C++ API
# for hermetic Bazel end-to-end tests without external cryptographic deps.

load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//tests/Examples/mpc/aby:__subpackages__"],
)

cc_library(
    name = "aby_ref_runtime",
    srcs = ["aby_ref_runtime.cpp"],
    hdrs = [
        "abycore/aby/abyparty.h",
        "abycore/circuit/arithmeticcircuits.h",
        "abycore/circuit/booleancircuits.h",
        "abycore/circuit/circuit.h",
        "abycore/circuit/share.h",
        "abycore/sharing/sharing.h",
    ],
    includes = ["."],
)
