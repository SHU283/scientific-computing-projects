cmake_minimum_required(VERSION 3.20)

project(FinalProjectEulerSolver LANGUAGES CXX)

# 先以现代 C++ 为基础，后续我们可以逐步接入 OpenMP 和 CUDA。
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FP_ENABLE_OPENMP "Enable OpenMP backend" ON)
option(FP_ENABLE_CUDA "Enable CUDA backend" OFF)
option(FP_PROFILE_CUDA "Generate CUDA line info and ptxas resource diagnostics" OFF)
option(FP_A11_REVIEW "Include the three A11 winner-only RHS experiments in the padding build" OFF)
option(FP_STRICT_FP "Disable CUDA FMA contraction on BOTH sides of a bitwise control experiment" OFF)
option(FP_LAUNCH_BOUNDS "Constrain experimental spatial kernels to two blocks/SM" OFF)
option(FP_NOINLINE "Disable inlining of experimental tile calculation" OFF)
set(FP_FIXED_SET "arithmetic" CACHE STRING "Static faces specializations: arithmetic, layout, global, shape, padding or all")
set_property(CACHE FP_FIXED_SET PROPERTY STRINGS arithmetic layout global shape padding all)
set(FP_MAX_REGISTERS "" CACHE STRING "Experimental spatial kernel register ceiling (empty=compiler default)")

if(FP_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
    else()
        message(WARNING "FP_ENABLE_CUDA=ON but no CUDA compiler was found. Building without CUDA.")
        set(FP_ENABLE_CUDA OFF)
    endif()
endif()

add_executable(final_project
    src/main.cpp
    src/core/analysis.cpp
    src/core/analysis2d.cpp
    src/core/config.cpp
    src/core/euler1d.cpp
    src/core/euler2d.cpp
    src/core/csv_writer.cpp
    src/core/csv_writer2d.cpp
    src/core/solver_factory.cpp
    src/methods/godunov_solver.cpp
    src/methods/godunov_solver_2d.cpp
    src/methods/muscl_solver.cpp
    src/methods/muscl_solver_2d.cpp
    src/methods/ader3_solver.cpp
    src/methods/ader3_euler_solver.cpp
    src/methods/ader3_euler_solver_2d.cpp
    src/methods/weno2_solver.cpp
    src/methods/weno2_solver_2d.cpp
    src/methods/weno3_solver.cpp
    src/methods/weno3_solver_2d.cpp
    src/problems/gaussian_advection_2d.cpp
    src/problems/sod_shock_tube.cpp
)

target_include_directories(final_project
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
)

if(FP_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(final_project PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(final_project PRIVATE FP_HAS_OPENMP=1)
    endif()
endif()

if(FP_ENABLE_CUDA)
    target_sources(final_project PRIVATE
        src/backends/cuda_backend.cu
        src/backends/common/rk_updates.cu
        src/backends/common/weno_cfl.cu
        src/backends/weno2/solver.cu
        src/backends/weno3/solver.cu
        src/backends/weno3/opt_solver.cu
        src/backends/weno3/opt_dispatch.cu
        src/backends/ader3/solver.cu
        src/backends/legacy/report1_solvers.cu
    )
    set_target_properties(final_project PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(final_project PRIVATE FP_HAS_CUDA=1)
    if(FP_A11_REVIEW)
        if(NOT FP_FIXED_SET STREQUAL "padding")
            message(FATAL_ERROR "FP_A11_REVIEW requires FP_FIXED_SET=padding")
        endif()
        target_compile_definitions(final_project PRIVATE FP_A11_REVIEW=1)
    endif()
    # Isolated OPT-01 correctness checks and CUDA Event launch-configuration sweep.
    add_executable(cfl_reduction_test experiments/cfl_reduction_test.cu
                   src/backends/common/weno_cfl.cu)
    target_include_directories(cfl_reduction_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
    set_target_properties(cfl_reduction_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    add_executable(gpu_info experiments/gpu_info.cu)
    add_executable(arithmetic_bench experiments/arithmetic_bench.cu)
    target_include_directories(arithmetic_bench PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src/backends/weno3)
    set_target_properties(arithmetic_bench gpu_info PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(FP_STRICT_FP)
        foreach(t final_project cfl_reduction_test arithmetic_bench)
            target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        endforeach()
    endif()
    if(FP_PROFILE_CUDA)
        foreach(t final_project cfl_reduction_test arithmetic_bench)
            target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo> $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
        endforeach()
    endif()
    if(NOT FP_FIXED_SET MATCHES "^(arithmetic|layout|global|shape|padding|all)$")
        message(FATAL_ERROR "FP_FIXED_SET expects arithmetic, layout, global, shape, padding or all")
    endif()
    set_property(SOURCE src/backends/weno3/solver.cu APPEND PROPERTY COMPILE_DEFINITIONS
        FP_FIXED_SET_${FP_FIXED_SET}=1)
    if(FP_MAX_REGISTERS)
        if(NOT FP_MAX_REGISTERS MATCHES "^(48|64|80|96|128)$" OR FP_LAUNCH_BOUNDS)
            message(FATAL_ERROR "Use one of 48/64/80/96/128, independently from FP_LAUNCH_BOUNDS")
        endif()
        set_property(SOURCE src/backends/weno3/opt_dispatch.cu APPEND PROPERTY COMPILE_OPTIONS "--maxrregcount=${FP_MAX_REGISTERS}")
    endif()
    set_property(SOURCE src/backends/weno3/opt_dispatch.cu APPEND PROPERTY COMPILE_DEFINITIONS
        FP_LAUNCH_BOUNDS=$<BOOL:${FP_LAUNCH_BOUNDS}> FP_NOINLINE=$<BOOL:${FP_NOINLINE}>)
else()
    target_sources(final_project PRIVATE src/backends/cuda_backend_stub.cpp)
endif()

message(STATUS "OpenMP enabled: ${FP_ENABLE_OPENMP}")
message(STATUS "CUDA enabled: ${FP_ENABLE_CUDA}")
