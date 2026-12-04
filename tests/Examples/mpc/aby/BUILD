load("@heir//tests/Examples/mpc/aby:test.bzl", "aby_end_to_end_test")

package(default_applicable_licenses = ["@heir//:license"])

aby_end_to_end_test(
    name = "nearest_neighbor_test",
    generated_lib_header = "nearest_neighbor_lib.h",
    mlir_src = "nearest_neighbor.mlir",
    test_src = "nearest_neighbor_test.cpp",
)

aby_end_to_end_test(
    name = "mixed_features_test",
    generated_lib_header = "mixed_features_lib.h",
    mlir_src = "mixed_features.mlir",
    test_src = "mixed_features_test.cpp",
)
