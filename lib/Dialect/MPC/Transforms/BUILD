load("@heir//lib/Transforms:transforms.bzl", "add_heir_transforms")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "Transforms",
    hdrs = [
        "Passes.h",
    ],
    deps = [
        ":ImplementKernels",
        ":Partition",
        ":pass_inc_gen",
        "@heir//lib/Dialect/MPC/IR:Dialect",
    ],
)

cc_library(
    name = "ImplementKernels",
    srcs = ["ImplementKernels.cpp"],
    hdrs = ["ImplementKernels.h"],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Analysis/MPCPartitionAnalysis:MPCSchemes",
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:TypeInterfaces",
        "@heir//lib/Dialect/Secret/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:DestinationStyleOpInterface",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
    ],
)

cc_library(
    name = "Partition",
    srcs = ["Partition.cpp"],
    hdrs = ["Partition.h"],
    deps = [
        ":pass_inc_gen",
        "@heir//lib/Analysis/MPCPartitionAnalysis",
        "@heir//lib/Analysis/MPCPartitionAnalysis:MPCSchemes",
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:TypeInterfaces",
        "@heir//lib/Dialect/Secret/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
    ],
)

add_heir_transforms(
    header_filename = "Passes.h.inc",
    pass_name = "MPC",
    td_file = "Passes.td",
)
