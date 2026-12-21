# anntile: tiled storage of AnnData counts. Copyright (C) 2026 Ning Wang. Licensed under the GNU Lesser General Public
# License, version 3 or (at your option) any later version; see LICENSE.
#
# Builds anntile's native libraries, libanntile_cpu.so and (with CUDA and nvCOMP) libanntile_gpu.so, into the
# package's _lib folder. scikit-build-core runs this when pip builds the package. The libraries have a plain C
# interface that Python loads with ctypes: they link neither Python nor torch, so one build serves every Python and
# torch version.
#
# Options:
#   ANNTILE_NATIVE    ON (default): build the native library; OFF: a pure-Python package (no compiler needed)
#   ANNTILE_CUDA      AUTO (default): give the CPU producer its device ring (batches copied to a GPU) when a CUDA
#                     toolkit is found, and build libanntile_gpu.so when nvCOMP is found too; ON: require both;
#                     OFF: build without CUDA
#   ZSTD_SOURCE_DIR   an unpacked zstd source release to build from, for machines without internet; by default the
#                     pinned release below is downloaded and checked
cmake_minimum_required(VERSION 3.26)
project(anntile LANGUAGES NONE)

option(ANNTILE_NATIVE "Build anntile's native library" ON)
if(NOT ANNTILE_NATIVE)
  message(STATUS "anntile: ANNTILE_NATIVE is OFF, building no native library")
  return()
endif()

enable_language(C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Export only the anntile_* functions (exports.map): zstd's symbols, and later the CUDA runtime's, stay private, so
# they can never be bound to another copy loaded into the same process (torch loads its own CUDA runtime globally)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# zstd, decompression only, linked statically. The release and its SHA-256 are pinned; ZSTD_SOURCE_DIR points at an
# unpacked copy instead (FetchContent's FETCHCONTENT_SOURCE_DIR_ZSTD does the same).
include(FetchContent)
set(ZSTD_VERSION 1.5.6)
if(ZSTD_SOURCE_DIR)
  set(FETCHCONTENT_SOURCE_DIR_ZSTD "${ZSTD_SOURCE_DIR}")
endif()
# Only the sources are needed: SOURCE_SUBDIR names a folder without a CMakeLists.txt, so zstd's own build is not used
FetchContent_Declare(zstd
  URL https://github.com/facebook/zstd/releases/download/v${ZSTD_VERSION}/zstd-${ZSTD_VERSION}.tar.gz
  URL_HASH SHA256=8c29e06cf42aacc1eafc4077ae2ec6c6fcb96a626157e0593d5e82a34fd403c1
  SOURCE_SUBDIR lib)
FetchContent_MakeAvailable(zstd)
enable_language(ASM)
file(GLOB ZSTD_SOURCES "${zstd_SOURCE_DIR}/lib/common/*.c" "${zstd_SOURCE_DIR}/lib/decompress/*.c"
     "${zstd_SOURCE_DIR}/lib/decompress/*.S")
add_library(zstd_decompress STATIC ${ZSTD_SOURCES})
target_include_directories(zstd_decompress PUBLIC "${zstd_SOURCE_DIR}/lib")
# Decompression from one thread per context: zstd's own thread pool is not needed
target_compile_definitions(zstd_decompress PRIVATE ZSTD_MULTITHREAD=0)

# A hash of the native sources, compiled in, so tests can check that the library they load was built from the
# sources under test (tests/conftest.py computes the same hash: SHA-256 over "<file name>:<file SHA-256>\n" lines of
# the csrc source files, by suffix so editor files are left out, sorted by name)
set(csrc "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
file(GLOB ANNTILE_NATIVE_FILES RELATIVE "${csrc}" "${csrc}/*.h" "${csrc}/*.cpp" "${csrc}/*.cu" "${csrc}/*.map")
list(SORT ANNTILE_NATIVE_FILES)
set(ANNTILE_HASH_INPUT "")
foreach(name IN LISTS ANNTILE_NATIVE_FILES)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/csrc/${name}" file_hash)
  string(APPEND ANNTILE_HASH_INPUT "${name}:${file_hash}\n")
endforeach()
string(SHA256 ANNTILE_SOURCE_HASH "${ANNTILE_HASH_INPUT}")

find_package(Threads REQUIRED)

# The store index and its C interface, compiled once into both libraries, so neither depends on the other at load
add_library(anntile_store OBJECT csrc/store_index.cpp csrc/c_api_store.cpp)
target_include_directories(anntile_store PUBLIC csrc)
target_compile_definitions(anntile_store PRIVATE ANNTILE_SOURCE_HASH="${ANNTILE_SOURCE_HASH}")
target_link_libraries(anntile_store PUBLIC zstd_decompress Threads::Threads)

# Bind a library's own calls to its own symbols and export only what exports.map lists
function(anntile_link_privately target)
  target_link_options(${target} PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-Bsymbolic"
                      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/csrc/exports.map")
  set_target_properties(${target} PROPERTIES LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/exports.map")
endfunction()

add_library(anntile_cpu SHARED csrc/c_api_cpu.cpp csrc/cpu_producer.cpp)
target_link_libraries(anntile_cpu PRIVATE anntile_store)
anntile_link_privately(anntile_cpu)

# The device ring needs only the CUDA runtime, linked statically (its symbols hidden like zstd's) so the library
# depends on no CUDA library file; libcuda, the driver, is loaded by the runtime when a device ring starts
set(ANNTILE_CUDA AUTO CACHE STRING "Build the device ring: AUTO, ON, or OFF")
set_property(CACHE ANNTILE_CUDA PROPERTY STRINGS AUTO ON OFF)
if(NOT ANNTILE_CUDA MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "anntile: ANNTILE_CUDA must be AUTO, ON, or OFF, got '${ANNTILE_CUDA}'")
endif()
if(NOT ANNTILE_CUDA STREQUAL "OFF")
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    target_compile_definitions(anntile_cpu PRIVATE ANNTILE_WITH_CUDA)
    target_link_libraries(anntile_cpu PRIVATE CUDA::cudart_static)
    # The statically linked CUDA runtime ships with its licence; a release build (ON) must have it
    set(cudart_eula "${CUDAToolkit_LIBRARY_ROOT}/EULA.txt")
    if(EXISTS "${cudart_eula}")
      install(FILES "${cudart_eula}" DESTINATION anntile/_lib RENAME LICENSE.cudart)
    elseif(ANNTILE_CUDA STREQUAL "ON")
      message(FATAL_ERROR "anntile: the CUDA toolkit has no EULA.txt at ${CUDAToolkit_LIBRARY_ROOT}, which must ship "
                          "with the statically linked CUDA runtime")
    else()
      message(WARNING "anntile: the CUDA toolkit has no EULA.txt at ${CUDAToolkit_LIBRARY_ROOT}; this build does not "
                      "ship the CUDA runtime's licence, so do not distribute it")
    endif()
    message(STATUS "anntile: building libanntile_cpu.so with its device ring (CUDA ${CUDAToolkit_VERSION})")
  elseif(ANNTILE_CUDA STREQUAL "ON")
    message(FATAL_ERROR "anntile: ANNTILE_CUDA is ON but no CUDA toolkit was found")
  else()
    message(STATUS "anntile: no CUDA toolkit found, building libanntile_cpu.so without its device ring")
  endif()
endif()

# The GPU library (GPU tiles) needs nvCOMP too, found in the nvidia-libnvcomp-cu12 wheel of the building Python. It
# is never bundled: it links libnvcomp.so.6 and finds it in that wheel at run time (RPATH, after _native.py has loaded
# it with NVIDIA's loader).
if(CUDAToolkit_FOUND)
  find_package(Python QUIET COMPONENTS Interpreter)
  if(Python_FOUND)
    execute_process(COMMAND "${Python_EXECUTABLE}" -c
                    "import nvidia.libnvcomp, os; print(os.path.dirname(nvidia.libnvcomp.__file__))"
                    OUTPUT_VARIABLE nvcomp_wheel OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(nvcomp_wheel)
    find_package(nvcomp CONFIG QUIET PATHS "${nvcomp_wheel}/lib64/cmake/nvcomp" NO_DEFAULT_PATH)
  endif()
  # The producer's kernels need the CUDA compiler. Default architectures: native code for Ampere (sm_80, 86),
  # Ada (sm_89), and Hopper (sm_90), plus sm_90 PTX that newer GPUs compile at load.
  include(CheckLanguage)
  check_language(CUDA)
  if(nvcomp_FOUND AND CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 80-real 86-real 89-real 90)
    endif()
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    enable_language(CUDA)
    add_library(anntile_gpu SHARED csrc/c_api_gpu.cpp csrc/gpu_tiles.cpp csrc/gpu_producer.cpp csrc/gpu_kernels.cu)
    set_target_properties(anntile_gpu PROPERTIES CUDA_VISIBILITY_PRESET hidden)
    target_compile_definitions(anntile_gpu PRIVATE ANNTILE_WITH_CUDA)
    target_link_libraries(anntile_gpu PRIVATE anntile_store CUDA::cudart_static nvcomp::nvcomp)
    anntile_link_privately(anntile_gpu)
    # From site-packages/anntile/_lib to site-packages/nvidia/libnvcomp/lib64
    set_target_properties(anntile_gpu PROPERTIES INSTALL_RPATH "$ORIGIN/../../nvidia/libnvcomp/lib64"
                                                 BUILD_WITH_INSTALL_RPATH ON)
    install(TARGETS anntile_gpu LIBRARY DESTINATION anntile/_lib)
    message(STATUS "anntile: building libanntile_gpu.so with nvCOMP ${nvcomp_VERSION} from ${nvcomp_wheel}")
  elseif(ANNTILE_CUDA STREQUAL "ON")
    message(FATAL_ERROR "anntile: ANNTILE_CUDA is ON but nvCOMP or the CUDA compiler was not found: install "
                        "nvidia-libnvcomp-cu12 in the building Python environment, and put nvcc on the PATH")
  else()
    # An isolated build (pip install . without --no-build-isolation) has no nvCOMP, so it builds no GPU library
    message(STATUS "anntile: nvCOMP or nvcc not found, building no GPU library (install nvidia-libnvcomp-cu12 in the "
                   "building Python environment, put nvcc on the PATH, and build without build isolation, to build it)")
  endif()
endif()

install(TARGETS anntile_cpu LIBRARY DESTINATION anntile/_lib)
install(FILES "${zstd_SOURCE_DIR}/LICENSE" DESTINATION anntile/_lib RENAME LICENSE.zstd)
