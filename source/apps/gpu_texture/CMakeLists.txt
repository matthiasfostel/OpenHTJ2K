cmake_policy(SET CMP0076 NEW)
# The pipeline is built into every target in OPENHTJ2K_GPUTEX_TARGETS: the open_htj2k_gputex
# tool and, with OPENHTJ2K_GPUTEX_NODE, the Node.js addon (node/, gputex_node.cpp).
target_sources(open_htj2k_gputex PRIVATE main_gputex.cpp)
if(TARGET open_htj2k_gputex_node)
  target_sources(open_htj2k_gputex_node PRIVATE node/gputex_node.cpp)
endif()
foreach(_t IN LISTS OPENHTJ2K_GPUTEX_TARGETS)
  target_sources(${_t}
      PRIVATE
          wavelet_synth.cpp
          block_codecs.cpp
          texture_pipeline.cpp
          texture_io.cpp
          cpu_topology.cpp
  )
endforeach()

# GPU backends (EXPERIMENTAL).  Kernels are written in Slang (shaders/*.slang) and compiled
# at build time to SPIR-V (embedded, run by the Vulkan backend), WGSL (embedded, run by the
# WebGPU backend) and Metal (written next to them, compile-checked for a later backend).
option(OPENHTJ2K_GPUTEX_VULKAN "open_htj2k_gputex: build the Vulkan compute backend" OFF)
option(OPENHTJ2K_GPUTEX_WEBGPU "open_htj2k_gputex: build the WebGPU compute backend (Dawn)" OFF)
if(OPENHTJ2K_GPUTEX_VULKAN OR OPENHTJ2K_GPUTEX_WEBGPU)
  find_program(OPENHTJ2K_SLANGC slangc DOC "Slang compiler")
  if(NOT OPENHTJ2K_SLANGC)
    message(FATAL_ERROR "the GPU backends need the Slang compiler: set OPENHTJ2K_SLANGC")
  endif()

  # <file>:<entry> of every kernel.
  set(_gputex_kernels "synth.slang:synth_level" "fused.slang:fused_region" "fused_encode_bc1.slang:fused_encode_bc1"
                      "fused_encode_etc2.slang:fused_encode_etc2" "coarse.slang:coarse_gather"
                      "coarse.slang:coarse_downsample" "coarse_encode_bc1.slang:coarse_encode_bc1"
                      "coarse_encode_etc2.slang:coarse_encode_etc2" "coarse_hints.slang:coarse_hints"
                      "fused_encode_bc3.slang:fused_encode_bc3" "fused_encode_etc2a.slang:fused_encode_etc2a"
                      "coarse_encode_bc3.slang:coarse_encode_bc3" "coarse_encode_etc2a.slang:coarse_encode_etc2a"
                      "ht_decode.slang:ht_decode"
                      "ht_decode_small.slang:ht_decode_small" "ht_decode_cleanup.slang:ht_decode_cleanup"
                      "expand.slang:expand_int16")
  # Shader modules the kernels import.
  set(_gputex_modules "${CMAKE_CURRENT_SOURCE_DIR}/shaders/bc1.slang" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/etc2.slang"
                      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/alpha.slang"
                      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ht_decode.slang"
                      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/fused.slang"
                      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/coarse.slang")
  set(_kdir "${CMAKE_CURRENT_BINARY_DIR}/kernels")
  set(_embed_args "")
  set(_spv_files "")
  foreach(_k IN LISTS _gputex_kernels)
    string(REPLACE ":" ";" _kv "${_k}")
    list(GET _kv 0 _file)
    list(GET _kv 1 _entry)
    set(_in "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${_file}")
    set(_out "${_kdir}/${_entry}")
    add_custom_command(
        OUTPUT "${_out}.spv" "${_out}.metal" "${_out}.wgsl"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_kdir}"
        COMMAND ${OPENHTJ2K_SLANGC} "${_in}" -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" -target spirv -entry ${_entry} -fvk-use-entrypoint-name -o "${_out}.spv"
        COMMAND ${OPENHTJ2K_SLANGC} "${_in}" -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" -target metal -entry ${_entry} -o "${_out}.metal"
        COMMAND ${OPENHTJ2K_SLANGC} "${_in}" -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" -target wgsl -entry ${_entry} -o "${_out}.wgsl"
        DEPENDS "${_in}" ${_gputex_modules}
        COMMENT "Slang: ${_file}:${_entry} -> SPIR-V, Metal, WGSL"
        VERBATIM)
    list(APPEND _embed_args "${_entry}=${_out}.spv=${_out}.wgsl")
    list(APPEND _spv_files "${_out}.spv" "${_out}.metal" "${_out}.wgsl")
  endforeach()
  set(_gen "${CMAKE_CURRENT_BINARY_DIR}/gputex_kernels.cpp")
  string(REPLACE ";" "|" _embed_args "${_embed_args}")
  add_custom_command(
      OUTPUT "${_gen}"
      COMMAND ${CMAKE_COMMAND} "-DOUT=${_gen}" "-DKERNELS=${_embed_args}"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_kernels.cmake"
      DEPENDS ${_spv_files} "${CMAKE_CURRENT_SOURCE_DIR}/embed_kernels.cmake"
      COMMENT "Embedding the kernels"
      VERBATIM)
  # The target is defined in the parent directory: generate through a target of this one.
  add_custom_target(open_htj2k_gputex_kernels DEPENDS "${_gen}")
  set_source_files_properties("${_gen}" TARGET_DIRECTORY open_htj2k_gputex PROPERTIES GENERATED TRUE)
  foreach(_t IN LISTS OPENHTJ2K_GPUTEX_TARGETS)
    add_dependencies(${_t} open_htj2k_gputex_kernels)
    target_sources(${_t} PRIVATE gpu/gpu_backends.cpp gpu/gpu_tile.cpp gpu/gpu_htdec.cpp gpu/gpu_fused.cpp
                                 "${_gen}")
    target_include_directories(${_t} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/gpu")
    target_compile_definitions(${_t} PRIVATE GPUTEX_GPU=1)
    target_link_libraries(${_t} PRIVATE ${CMAKE_DL_LIBS})
  endforeach()

  if(OPENHTJ2K_GPUTEX_VULKAN)
    set(OPENHTJ2K_VULKAN_INCLUDE_DIR "" CACHE PATH "Directory holding vulkan/vulkan.h (default: searched)")
    if(NOT EXISTS "${OPENHTJ2K_VULKAN_INCLUDE_DIR}/vulkan/vulkan.h")
      # find_path skips its search when its result variable is already in the cache (even
      # empty), so search into a variable of its own.
      find_path(OPENHTJ2K_GPUTEX_VULKAN_H_DIR vulkan/vulkan.h)
      if(OPENHTJ2K_GPUTEX_VULKAN_H_DIR)
        set(OPENHTJ2K_VULKAN_INCLUDE_DIR "${OPENHTJ2K_GPUTEX_VULKAN_H_DIR}" CACHE PATH
            "Directory holding vulkan/vulkan.h (default: searched)" FORCE)
      endif()
    endif()
    if(NOT EXISTS "${OPENHTJ2K_VULKAN_INCLUDE_DIR}/vulkan/vulkan.h")
      message(FATAL_ERROR "OPENHTJ2K_GPUTEX_VULKAN needs the Vulkan headers: set OPENHTJ2K_VULKAN_INCLUDE_DIR")
    endif()
    foreach(_t IN LISTS OPENHTJ2K_GPUTEX_TARGETS)
      target_sources(${_t} PRIVATE gpu/vk_device.cpp)
      target_compile_definitions(${_t} PRIVATE GPUTEX_HAVE_VULKAN=1)
    endforeach()
    set_source_files_properties(gpu/vk_device.cpp TARGET_DIRECTORY open_htj2k_gputex PROPERTIES
                                INCLUDE_DIRECTORIES "${OPENHTJ2K_VULKAN_INCLUDE_DIR}")
  endif()

  if(OPENHTJ2K_GPUTEX_WEBGPU)
    # A Dawn binary release (include/dawn/webgpu.h, lib64/libdawn.so), for example
    # webgpu-dawn-138.0.7204.168 from github.com/shader-slang/webgpu-dawn-binaries.  The
    # library is loaded at run time ($GPUTEX_DAWN_LIB overrides the configured path).
    set(OPENHTJ2K_DAWN_DIR "" CACHE PATH "Dawn binary release (include/dawn/webgpu.h, lib64/libdawn.so)")
    if(NOT EXISTS "${OPENHTJ2K_DAWN_DIR}/include/dawn/webgpu.h")
      message(FATAL_ERROR "OPENHTJ2K_GPUTEX_WEBGPU needs Dawn: set OPENHTJ2K_DAWN_DIR")
    endif()
    set(_dawn_lib "${OPENHTJ2K_DAWN_DIR}/lib64/libdawn.so")
    if(NOT EXISTS "${_dawn_lib}")
      set(_dawn_lib "${OPENHTJ2K_DAWN_DIR}/lib/libdawn.so")
    endif()
    foreach(_t IN LISTS OPENHTJ2K_GPUTEX_TARGETS)
      target_sources(${_t} PRIVATE gpu/wgpu_device.cpp)
      target_compile_definitions(${_t} PRIVATE GPUTEX_HAVE_WEBGPU=1)
    endforeach()
    set_source_files_properties(gpu/wgpu_device.cpp TARGET_DIRECTORY open_htj2k_gputex PROPERTIES
                                INCLUDE_DIRECTORIES "${OPENHTJ2K_DAWN_DIR}/include"
                                COMPILE_DEFINITIONS "GPUTEX_DAWN_LIBRARY=\"${_dawn_lib}\"")
  endif()
endif()
