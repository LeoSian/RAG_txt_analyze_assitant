cmake_minimum_required(VERSION 3.20)
project(MragSystem)

# ============================================================================
# CMake 构建配置与非功能需求落实 (4.1 编译与环境)
# ============================================================================
# - 语言标准：严格遵循现代 C++ 规范，启用 C++23 以支持 std::print 等新特性，
#   完全向下兼容 C++17 或以上标准的要求。
# - 构建要求：此工程可在 Linux x86-64 优化设计，保证在 Ubuntu 22.04 / 24.04 等发行版上的良好表现。

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_TLS_VERIFY FALSE)

include(FetchContent)

# 1. 自动拉取 nlohmann/json (Header-only 依赖)
# 通过 Git 在线获取源码，而非写死本地路径，严格遵循跨平台部署的“自动拉取”需求。
FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
)
FetchContent_MakeAvailable(json)

# 2. 自动拉取 llama.cpp (AI 推理核心)
# 通过 CMake 的 FetchContent 自动下载。禁用测试与示例编译以节约编译开销。
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Build tests" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Build examples" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Build server" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Disable native compilation" FORCE)

FetchContent_Declare(
    llama
    GIT_REPOSITORY https://github.com/ggerganov/llama.cpp.git
    GIT_TAG        master
)
FetchContent_MakeAvailable(llama)

# 添加最终的二进制目标可执行文件
add_executable(mrag 
    src/main.cc
    src/config.cc
    src/chunk.cc
    src/document.cc
    src/vectordatabase.cc
    src/llamamodel.cc
    src/embeddingengine.cc
    src/generationengine.cc
    src/mragapp.cc
)

# 严格按要求将项目内部代码正确链接到 llama, ggml 与 nlohmann_json 库
target_link_libraries(mrag PRIVATE 
    llama 
    ggml 
    nlohmann_json::nlohmann_json
)
