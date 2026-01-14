cmake_minimum_required(VERSION 3.15)  
project(pitchshifter VERSION 1.0.0)  
  
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_ARCHITECTURES "x86_64")

set(PLUGIN_NAME autotune)
set(PLUGIN_DATA ${PLUGIN_NAME}Data)

if(MSVC)
    add_compile_options(/arch:AVX2 /D_USE_MATH_DEFINES /DNOMINMAX /DUSE_BUILTIN_FFT /DUSE_BQRESAMPLER /DPROCESS_SAMPLE_TYPE=float /Ox)
else()
    # GCC/Clang 对应选项
    add_compile_options(-mavx2 -D_USE_MATH_DEFINES -DUSE_PTHREADS -DNOMINMAX -DUSE_BUILTIN_FFT -DUSE_BQRESAMPLER -DPROCESS_SAMPLE_TYPE=float -O3)
    add_link_options(-static -static-libgcc -static-libstdc++)
endif()


# 添加子模块  
add_subdirectory(soundtouch)  
add_subdirectory(World)

include_directories(
    src
    World/
    World/src
    rubberband/rubberband
    soundtouch/source/SoundStretch
)


# 添加可执行文件的目标  
add_executable(pitchshifter_cli 
    src/main.cpp
    soundtouch/source/SoundStretch/WavFile.cpp
    
	rubberband/src/rubberband-c.cpp
	rubberband/src/RubberBandLiveShifter.cpp
	rubberband/src/RubberBandStretcher.cpp
	rubberband/src/faster/AudioCurveCalculator.cpp
	rubberband/src/faster/CompoundAudioCurve.cpp
	rubberband/src/faster/HighFrequencyAudioCurve.cpp
	rubberband/src/faster/SilentAudioCurve.cpp
	rubberband/src/faster/PercussiveAudioCurve.cpp
	rubberband/src/faster/R2Stretcher.cpp
	rubberband/src/faster/StretcherChannelData.cpp
	rubberband/src/faster/StretcherProcess.cpp
	rubberband/src/common/Allocators.cpp
	rubberband/src/common/BQResampler.cpp
	rubberband/src/common/FFT.cpp
	rubberband/src/common/Log.cpp
	rubberband/src/common/Profiler.cpp
	rubberband/src/common/Resampler.cpp
	rubberband/src/common/StretchCalculator.cpp
	rubberband/src/common/sysutils.cpp
	rubberband/src/common/mathmisc.cpp
	rubberband/src/common/Thread.cpp
	rubberband/src/finer/R3Stretcher.cpp
	rubberband/src/finer/R3LiveShifter.cpp
)


# 确保 SoundTouch 和 World 被编译为静态库
set_target_properties(SoundTouch PROPERTIES LINK_SEARCH_START_STATIC ON)
set_target_properties(world PROPERTIES LINK_SEARCH_START_STATIC ON)
set_target_properties(world_tool PROPERTIES LINK_SEARCH_START_STATIC ON)

# 链接静态库
target_link_libraries(pitchshifter_cli PRIVATE SoundTouch world world_tool)

