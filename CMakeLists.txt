cmake_minimum_required(VERSION 3.16)

project(spine_tensor_types
    VERSION 0.2.0
    DESCRIPTION "Header-only C++17 tensor layout & block-scale type system for Spine kernels"
    LANGUAGES CXX
)

include(GNUInstallDirs)

add_library(spine_tensor_types INTERFACE)
add_library(spine::tensor_types ALIAS spine_tensor_types)

target_compile_features(spine_tensor_types INTERFACE cxx_std_17)

target_include_directories(spine_tensor_types
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# Install rules
install(
    TARGETS spine_tensor_types
    EXPORT spine_tensor_types_targets
)

install(
    DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(
    EXPORT spine_tensor_types_targets
    FILE spine_tensor_typesTargets.cmake
    NAMESPACE spine::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/spine_tensor_types
)

# Tests & Samples (enabled by default when built as top-level project)
set(SPINE_TENSOR_TYPES_IS_TOP_LEVEL OFF)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(SPINE_TENSOR_TYPES_IS_TOP_LEVEL ON)
endif()

option(SPINE_TENSOR_TYPES_BUILD_TESTS   "Build spine-tensor-types unit & compile-fail tests" ${SPINE_TENSOR_TYPES_IS_TOP_LEVEL})
option(SPINE_TENSOR_TYPES_BUILD_SAMPLES "Build spine-tensor-types GEMM samples" ${SPINE_TENSOR_TYPES_IS_TOP_LEVEL})

if(SPINE_TENSOR_TYPES_BUILD_TESTS OR SPINE_TENSOR_TYPES_BUILD_SAMPLES)
    enable_testing()
endif()

if(SPINE_TENSOR_TYPES_BUILD_TESTS)
    add_executable(test_tensor_types tests/test_tensor_types.cpp)
    target_link_libraries(test_tensor_types PRIVATE spine::tensor_types)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_tensor_types PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME test_tensor_types COMMAND test_tensor_types)
    set_tests_properties(test_tensor_types PROPERTIES LABELS "unit")

    # Negative compile tests (compile-fail): each target MUST fail to compile
    set(SPINE_TENSOR_TYPES_COMPILE_FAIL_TESTS
        cf_layout_mismatch
        cf_drop_const
        cf_strengthen_align
        cf_bad_scale_group
        cf_bad_aos_order
        cf_non_trivial_type
        cf_bad_two_level_group
    )
    foreach(cf_name IN LISTS SPINE_TENSOR_TYPES_COMPILE_FAIL_TESTS)
        add_executable(${cf_name} EXCLUDE_FROM_ALL tests/compile_fail/${cf_name}.cpp)
        target_link_libraries(${cf_name} PRIVATE spine::tensor_types)
        add_test(
            NAME ${cf_name}
            COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${cf_name}
        )
        set_tests_properties(${cf_name} PROPERTIES
            WILL_FAIL TRUE
            LABELS "compile_fail"
        )
    endforeach()
endif()

if(SPINE_TENSOR_TYPES_BUILD_SAMPLES)
    set(SPINE_TENSOR_TYPES_SAMPLES
        gemm_f16_vfwmadot
        gemm_f16_4x8x32
        gemm_q8_block_scale
        gemm_fp8_w4_block_scale
        gemm_asym_and_two_level
    )
    foreach(sample_name IN LISTS SPINE_TENSOR_TYPES_SAMPLES)
        add_executable(sample_${sample_name} samples/${sample_name}.cpp)
        target_link_libraries(sample_${sample_name} PRIVATE spine::tensor_types)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(sample_${sample_name} PRIVATE -Wall -Wextra -Werror)
        endif()
        add_test(NAME sample_${sample_name} COMMAND sample_${sample_name})
        set_tests_properties(sample_${sample_name} PROPERTIES LABELS "sample")
    endforeach()
endif()
