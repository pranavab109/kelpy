
cmake_minimum_required(VERSION 3.22)
project(kelpy VERSION 0.1.0 LANGUAGES CXX)

# SME GEMM (Apple M4/M5 and later, arm64 only).  Off-device CI can use -DKELPY_SME_STUB=ON to
# build the same driver against plain C++ stand-ins for the two assembly kernels.
option(KELPY_SME_STUB "Build the SME GEMM driver with C++ stand-in kernels (testing only)" OFF)
set(KELPY_SME_ENABLED OFF)
if(APPLE AND NOT KELPY_SME_STUB)
    # the .s files are arm64-only: skip them if a universal2/x86_64 slice is requested
    set(_archs "${CMAKE_OSX_ARCHITECTURES}")
    if(_archs STREQUAL "" AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(_archs "arm64")
    endif()
    if(_archs STREQUAL "arm64")
        enable_language(ASM)
        set(KELPY_SME_ENABLED ON)
    endif()
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Modern Python discovery
set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Find Homebrew OpenMP on macOS
if(APPLE)
    execute_process(
        COMMAND brew --prefix libomp
        OUTPUT_VARIABLE OPENMP_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE BREW_RESULT
    )

    if(BREW_RESULT EQUAL 0)
        list(PREPEND CMAKE_PREFIX_PATH "${OPENMP_PREFIX}")
        set(OpenMP_ROOT "${OPENMP_PREFIX}")
    endif()
endif()

# Build Python extension
pybind11_add_module(kelpy NO_EXTRAS src/kelpy/kelpy.cpp)
target_include_directories(kelpy PRIVATE src/kelpy)

if(KELPY_SME_ENABLED)
    set(KELPY_SME_ASM
        src/kelpy/sme/t1664_macro_pf.s
        src/kelpy/sme/t1664_macro_pf_db.s)
    set_source_files_properties(${KELPY_SME_ASM} PROPERTIES
        LANGUAGE ASM
        COMPILE_OPTIONS "-march=armv9.2-a+sme2")
    target_sources(kelpy PRIVATE ${KELPY_SME_ASM})
    target_compile_definitions(kelpy PRIVATE KELPY_SME=1)
elseif(KELPY_SME_STUB)
    target_compile_definitions(kelpy PRIVATE KELPY_SME_STUB=1)
endif()

# Compiler optimizations
if(MSVC)
    target_compile_options(kelpy PRIVATE /O2 /fp:fast)
else()
    # -fno-finite-math-only: attention masks use -inf, which plain -ffast-math lets the compiler
    # assume never occurs
    target_compile_options(kelpy PRIVATE -O3 -ffast-math -fno-finite-math-only -Wall)
endif()

# OpenMP configuration
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")

    # LLVM installation directory
    set(LLVM_ROOT "$ENV{LLVM_ROOT}")

    if(NOT EXISTS "${LLVM_ROOT}/lib/clang/20/include/omp.h")
        message(FATAL_ERROR "LLVM OpenMP header not found")
    endif()

    if(NOT EXISTS "${LLVM_ROOT}/lib/libomp.lib")
        message(FATAL_ERROR "LLVM OpenMP library not found")
    endif()

    target_include_directories(kelpy PRIVATE
        "${LLVM_ROOT}/lib/clang/20/include"
    )

    # Enable OpenMP with clang-cl
    target_compile_options(kelpy PRIVATE
        -Xclang -fopenmp
    )

    target_link_libraries(kelpy PRIVATE
        "${LLVM_ROOT}/lib/libomp.lib"
    )

    # Windows does not provide the POSIX ssize_t type.
    # Use Python's pointer-sized signed integer type instead.
    target_compile_definitions(kelpy PRIVATE
        ssize_t=Py_ssize_t
    )

else()

    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(kelpy PRIVATE OpenMP::OpenMP_CXX)

endif()

# Install extension into wheel
install(TARGETS kelpy
    LIBRARY DESTINATION .
    RUNTIME DESTINATION .
)
