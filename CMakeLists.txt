cmake_minimum_required(VERSION 3.24)

# Target macOS 15.0+ by default (matches README requirement; prevents host-SDK minos from
# breaking portability or folding @available guards). Must be set before project(); FORCE
# upgrades an empty cached value from pre-Wave0 build directories while preserving explicit overrides.
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS deployment version" FORCE)
endif()

project(mometal LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_executable(mometal
    src/safetensors.mm
    src/metal_ctx.mm
    src/ane_mlp.mm
    src/ane_share.mm
    src/ane_builder.mm
    src/dflash.mm
    src/vision.mm
    src/tokenizer.mm
    src/sampler.cpp
    src/qwen38.mm
    src/inkling2.mm
    src/server.cpp
    src/main.mm
)

target_include_directories(mometal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_compile_definitions(mometal PRIVATE
    MOMETAL_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    MOMETAL_METALLIB_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)

option(MOMETAL_ENABLE_LTO "Enable ThinLTO in Release builds (AppleClang)" ON)

target_compile_options(mometal PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release,RelWithDebInfo>:-fno-math-errno>
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-unused-function
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

if(MOMETAL_ENABLE_LTO AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(mometal PRIVATE $<$<CONFIG:Release>:-flto=thin>)
    target_link_options(mometal PRIVATE $<$<CONFIG:Release>:-flto=thin>)
endif()

if(APPLE)
    target_link_options(mometal PRIVATE $<$<CONFIG:Release>:-Wl,-dead_strip>)
endif()

target_link_libraries(mometal PRIVATE
    "-framework Foundation"
    "-framework Metal"
    "-framework CoreFoundation"
    "-framework CoreGraphics"
    "-framework ImageIO"
    "-framework CoreML"
    "-framework CoreVideo"
    "-framework IOSurface"
)

# Optional build-time .metallib precompilation (eliminates ~1.24 s cold shader compile when MetalToolchain is installed)
execute_process(
    COMMAND xcrun -sdk macosx metal --version
    RESULT_VARIABLE MOMETAL_HAS_METAL_RC
    OUTPUT_QUIET ERROR_QUIET
)
execute_process(
    COMMAND xcrun -sdk macosx --find metallib
    RESULT_VARIABLE MOMETAL_HAS_METALLIB_RC
    OUTPUT_QUIET ERROR_QUIET
)

if(MOMETAL_HAS_METAL_RC EQUAL 0 AND MOMETAL_HAS_METALLIB_RC EQUAL 0)
    message(STATUS "mometal: Metal offline toolchain detected; precompiling .metallib shaders into ${CMAKE_CURRENT_BINARY_DIR}")

    # Probe exact relaxed-math & opt flags supported by this Xcode MetalToolchain so -INFINITY / isfinite()
    # are NEVER folded away (avoids -ffast-math / -ffinite-math-only NaN hazards in attention & sampling).
    set(_MOMETAL_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_flag_probe.metal")
    set(_MOMETAL_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_flag_probe.air")
    file(WRITE "${_MOMETAL_PROBE_SRC}" "#include <metal_stdlib>\nusing namespace metal;\nkernel void _probe(device float* x [[buffer(0)]]) { x[0] = isfinite(x[0]) ? x[0] : -INFINITY; }\n")

    set(_MOMETAL_MIN_OS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    if(NOT _MOMETAL_MIN_OS)
        set(_MOMETAL_MIN_OS "15.0")
    endif()
    set(_MOMETAL_MIN_OS_FLAG "-mmacosx-version-min=${_MOMETAL_MIN_OS}")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal3.0 "${_MOMETAL_MIN_OS_FLAG}" "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_MIN_OS_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(NOT _MOMETAL_MIN_OS_RC EQUAL 0)
        set(_MOMETAL_MIN_OS_FLAG "")
    endif()

    set(_MOMETAL_OPT_FLAG "-O2")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal3.0 ${_MOMETAL_MIN_OS_FLAG} -O3 "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_O3_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(_MOMETAL_O3_RC EQUAL 0)
        set(_MOMETAL_OPT_FLAG "-O3")
    endif()

    set(_MOMETAL_MATH_FLAGS "-fno-fast-math")
    foreach(_CAND IN ITEMS
        "-fmetal-math-mode=relaxed -fmetal-math-fp32-functions=fast"
        "-fmath-mode=relaxed -fmath-floating-point-functions=fast"
        "-fmetal-math-mode=relaxed"
        "-fmath-mode=relaxed"
        "-ffast-math -fno-finite-math-only"
    )
        separate_arguments(_CAND_ARGS UNIX_COMMAND "${_CAND}")
        execute_process(
            COMMAND xcrun -sdk macosx metal -c -std=metal3.0 ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_CAND_ARGS} "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
            RESULT_VARIABLE _CAND_RC
            OUTPUT_QUIET ERROR_QUIET
        )
        if(_CAND_RC EQUAL 0)
            set(_MOMETAL_MATH_FLAGS ${_CAND_ARGS})
            break()
        endif()
    endforeach()
    file(REMOVE "${_MOMETAL_PROBE_SRC}" "${_MOMETAL_PROBE_AIR}")
    message(STATUS "mometal: Metal offline compiler flags: ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS}")

    set(MOMETAL_METALLIBS "")
    function(mometal_add_metallib TAG SRC_NAME STD_VER OUT_SUFFIX)
        set(SRC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SRC_NAME}")
        set(AIR_PATH "${CMAKE_CURRENT_BINARY_DIR}/${TAG}_${OUT_SUFFIX}.air")
        set(LIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/${TAG}_${OUT_SUFFIX}.metallib")
        add_custom_command(
            OUTPUT "${LIB_PATH}"
            BYPRODUCTS "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metal -c -std=${STD_VER} ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS} "${SRC_PATH}" -o "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metallib "${AIR_PATH}" -o "${LIB_PATH}"
            DEPENDS "${SRC_PATH}"
            COMMENT "Precompiling Metal shader ${SRC_NAME} (${STD_VER}) -> ${TAG}_${OUT_SUFFIX}.metallib"
            VERBATIM
        )
        list(APPEND MOMETAL_METALLIBS "${LIB_PATH}")
        set(MOMETAL_METALLIBS "${MOMETAL_METALLIBS}" PARENT_SCOPE)
    endfunction()

    mometal_add_metallib("common"   "common.metal"   "metal3.0" "m30")
    mometal_add_metallib("qwen38"   "qwen38.metal"   "metal3.0" "m30")
    mometal_add_metallib("dflash"   "dflash.metal"   "metal3.0" "m30")
    mometal_add_metallib("inkling2" "inkling2.metal" "metal3.0" "m30")
    mometal_add_metallib("vision"   "vision.metal"   "metal3.0" "m30")
    mometal_add_metallib("vision"   "vision.metal"   "metal3.1" "m31")

    add_custom_target(mometal_shaders ALL DEPENDS ${MOMETAL_METALLIBS})
    add_dependencies(mometal mometal_shaders)
else()
    message(STATUS "mometal: Metal offline toolchain unavailable (install via 'xcodebuild -downloadComponent MetalToolchain' to enable .metallib precompile); using runtime Metal shader cache")
endif()

install(TARGETS mometal RUNTIME DESTINATION bin)
# Install .metal sources BEFORE precompiled .metallib files so installed .metallib mtime >= .metal mtime
install(DIRECTORY shaders/ DESTINATION share/mometal/shaders FILES_MATCHING PATTERN "*.metal")
if(MOMETAL_HAS_METAL_RC EQUAL 0 AND MOMETAL_HAS_METALLIB_RC EQUAL 0)
    install(FILES ${MOMETAL_METALLIBS} DESTINATION share/mometal/shaders)
endif()

include(CTest)
if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tests/run_tests.sh")
    add_test(
        NAME wave0_regression
        COMMAND bash "${CMAKE_SOURCE_DIR}/tests/run_tests.sh"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()
