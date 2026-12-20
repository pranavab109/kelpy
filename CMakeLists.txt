
cmake_minimum_required(VERSION 3.22)
project(kelpy LANGUAGES CXX)


set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Modern Python discovery
set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# SME GEMM (Apple M4/M5 and later, arm64 only).
#   -DKELPY_SME=AUTO (default)  use it when building for Apple arm64 with an assembler that knows SME
#   -DKELPY_SME=ON              same, but fail the configure if it cannot be used
#   -DKELPY_SME=OFF             never build it
#   -DKELPY_SME_STUB=ON         off-device CI: the same driver on plain C++ stand-in kernels
# At run time the extension still checks the CPU (sysctl) and falls back to the C++ kernels.
set(KELPY_SME "AUTO" CACHE STRING "Build the Apple SME GEMM path: AUTO, ON or OFF")
set_property(CACHE KELPY_SME PROPERTY STRINGS AUTO ON OFF)
option(KELPY_SME_STUB "Build the SME GEMM driver with C++ stand-in kernels (testing only)" OFF)
set(KELPY_SME_ENABLED OFF)
if(APPLE AND NOT KELPY_SME_STUB AND NOT KELPY_SME STREQUAL "OFF")
    # the .s files are arm64-only: skip them for x86_64 / universal2 builds
    set(_archs "${CMAKE_OSX_ARCHITECTURES}")
    if(_archs STREQUAL "" AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(_archs "arm64")
    endif()
    if(_archs STREQUAL "arm64")
        enable_language(ASM)
        # does this toolchain assemble SME?  (Xcode 16 / clang 16 or newer)
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -arch arm64 -march=armv9.2-a+sme2 -c -x assembler
                    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/sme_probe.s -o ${CMAKE_BINARY_DIR}/sme_probe.o
            RESULT_VARIABLE _sme_probe_rc OUTPUT_QUIET ERROR_QUIET)
        if(_sme_probe_rc EQUAL 0)
            set(KELPY_SME_ENABLED ON)
        elseif(KELPY_SME STREQUAL "ON")
            message(FATAL_ERROR "KELPY_SME=ON but this compiler cannot assemble SME (need Xcode 16+)")
        else()
            message(WARNING "kelpy: compiler cannot assemble SME - building without the SME GEMM path")
        endif()
    elseif(KELPY_SME STREQUAL "ON")
        message(FATAL_ERROR "KELPY_SME=ON needs an arm64-only build (CMAKE_OSX_ARCHITECTURES=arm64)")
    endif()
endif()
message(STATUS "kelpy: SME GEMM path: ${KELPY_SME_ENABLED}  (stub: ${KELPY_SME_STUB})")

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
    target_compile_definitions(kelpy PRIVATE _CRT_SECURE_NO_WARNINGS)   # std::getenv
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # clang-cl: /fp:fast also assumes no infinities; keep -inf attention masks working
        target_compile_options(kelpy PRIVATE -clang:-fno-finite-math-only)
    endif()
else()
    # -fno-finite-math-only: attention masks use -inf, which plain -ffast-math lets the compiler
    # assume never occurs
    target_compile_options(kelpy PRIVATE -O3 -ffast-math -fno-finite-math-only -Wall)
endif()

# OpenMP configuration
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")

    # LLVM installation directory
    set(LLVM_ROOT "$ENV{LLVM_ROOT}")

    # clang's resource directory is versioned (lib/clang/<major>/include): do not hard-code it
    file(GLOB _omp_headers "${LLVM_ROOT}/lib/clang/*/include/omp.h")
    if(NOT _omp_headers)
        message(FATAL_ERROR "LLVM OpenMP header not found under ${LLVM_ROOT}/lib/clang/*/include")
    endif()
    list(SORT _omp_headers COMPARE NATURAL ORDER DESCENDING)
    list(GET _omp_headers 0 _omp_header)
    get_filename_component(_omp_include_dir "${_omp_header}" DIRECTORY)

    if(NOT EXISTS "${LLVM_ROOT}/lib/libomp.lib")
        message(FATAL_ERROR "LLVM OpenMP library not found")
    endif()

    target_include_directories(kelpy PRIVATE
        "${_omp_include_dir}"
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
