load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "MPCPartitionSolver",
    srcs = ["MPCPartitionSolver.cpp"],
    hdrs = ["MPCPartitionSolver.h"],
    deps = [
        "@com_google_absl//absl/status:statusor",
        "@com_google_ortools//ortools/math_opt/cpp:math_opt",
        "@com_google_ortools//ortools/math_opt/solvers:gscip_solver",
    ],
)

cc_test(
    name = "MPCPartitionSolverTest",
    size = "small",
    srcs = ["MPCPartitionSolverTest.cpp"],
    deps = [
        ":MPCPartitionSolver",
        "@googletest//:gtest_main",
    ],
)

cc_library(
    name = "MPCSchemes",
    srcs = ["MPCSchemes.cpp"],
    hdrs = ["MPCSchemes.h"],
    deps = [
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:TypeInterfaces",
        "@heir//lib/Dialect/Secret/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
    ],
)

cc_library(
    name = "MPCPartitionAnalysis",
    srcs = ["MPCPartitionAnalysis.cpp"],
    hdrs = ["MPCPartitionAnalysis.h"],
    deps = [
        ":MPCPartitionSolver",
        ":MPCSchemes",
        "@heir//lib/Analysis/SecretnessAnalysis",
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:TypeInterfaces",
        "@heir//lib/Dialect/Secret/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:DialectUtils",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:LoopLikeInterface",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
    ],
)

cc_test(
    name = "MPCPartitionAnalysisTest",
    size = "small",
    srcs = ["MPCPartitionAnalysisTest.cpp"],
    deps = [
        ":MPCPartitionAnalysis",
        "@googletest//:gtest_main",
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/Secret/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
    ],
)
