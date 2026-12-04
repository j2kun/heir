"""Macro for compiled and executed end-to-end ABY MPC tests."""

load("@heir//tools:heir-opt.bzl", "heir_opt")
load("@heir//tools:heir-translate.bzl", "heir_translate")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

_DEFAULT_ABY_RUNTIME = "@heir//tests/Examples/mpc/aby/aby_ref_runtime"

def aby_end_to_end_test(
        name,
        mlir_src,
        test_src,
        generated_lib_header,
        heir_opt_flags = ["--mpc-partition", "--mpc-implement-kernels"],
        heir_translate_flags = [],
        aby_runtime_dep = _DEFAULT_ABY_RUNTIME,
        size = "small",
        tags = [],
        deps = [],
        **kwargs):
    """Compiles an MLIR program via heir-opt + heir-translate --emit-aby and runs a cc_test.

    Args:
      name: Name of the cc_test target and basename for generated artifacts.
      mlir_src: Input MLIR file.
      test_src: GoogleTest C++ driver source file.
      generated_lib_header: Filename of the generated header to #include in test_src.
      heir_opt_flags: Pass pipeline flags for heir-opt.
      heir_translate_flags: Extra flags for heir-translate (e.g. party mappings).
      aby_runtime_dep: ABY C++ library target (defaults to the hermetic
        API-faithful reference runtime; swappable to an upstream @aby target).
      size: Bazel test size.
      tags: Bazel tags.
      deps: Additional cc_library/cc_test deps.
      **kwargs: Extra kwargs forwarded to cc_library and cc_test.
    """
    heir_opt_name = "%s_heir_opt" % name
    lowered_mlir = "%s_lowered.mlir" % name
    generated_cc = "%s_lib.cc" % name
    cc_lib_name = "%s_cc_lib" % name

    if heir_opt_flags:
        heir_opt(
            name = heir_opt_name,
            src = mlir_src,
            pass_flags = heir_opt_flags,
            generated_filename = lowered_mlir,
            externalize_constants = False,
        )
    else:
        lowered_mlir = mlir_src

    heir_translate(
        name = name + ".heir_translate_cc",
        src = lowered_mlir,
        pass_flags = heir_translate_flags + ["--emit-aby"],
        generated_filename = generated_cc,
    )
    heir_translate(
        name = name + ".heir_translate_h",
        src = lowered_mlir,
        pass_flags = heir_translate_flags + ["--emit-aby-header"],
        generated_filename = generated_lib_header,
    )

    cc_library(
        name = cc_lib_name,
        srcs = [generated_cc],
        hdrs = [generated_lib_header],
        deps = deps + [aby_runtime_dep],
        tags = tags,
        **kwargs
    )

    cc_test(
        name = name,
        srcs = [test_src],
        deps = deps + [
            ":" + cc_lib_name,
            aby_runtime_dep,
            "@googletest//:gtest_main",
        ],
        size = size,
        tags = tags,
        **kwargs
    )
