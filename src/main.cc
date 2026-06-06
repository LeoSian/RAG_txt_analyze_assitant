#include "mragapp.h"
#include <iostream>
#include <print>
#include <string_view>
#include <vector>
#include <memory>
#include <stdexcept>
#include <llama.h> // 必须包含该头文件才能调用 llama_log_set


// 空回调函数：屏蔽 llama.cpp 的底层日志，仅保留自定义的进度信息
// 使用 static_cast<void> 明确告诉编译器这些参数在此处不需要使用
static void silent_llama_log_callback(ggml_log_level level, const char* text, void* user_data) {
    // 使用 static_cast<void> 显式表示忽略参数
    static_cast<void>(level);
    static_cast<void>(text);
    static_cast<void>(user_data);
}

// 基于 RAII 的日志抑制器
class LlamaLoggerGuard final {
public:
    LlamaLoggerGuard() {
        // 构造即获取资源：注册空回调和关闭底层日志
        llama_log_set(silent_llama_log_callback, nullptr);
    }

    ~LlamaLoggerGuard() noexcept {
        // 析构中标记 noexcept，防止异常传播导致 std::terminate
    }

    // 禁用复制和移动，因为该守护对象全局只能存在一份
    LlamaLoggerGuard(const LlamaLoggerGuard&) = delete;
    LlamaLoggerGuard& operator=(const LlamaLoggerGuard&) = delete;
    LlamaLoggerGuard(LlamaLoggerGuard&&) = delete;
    LlamaLoggerGuard& operator=(LlamaLoggerGuard&&) = delete;
};

// 遵循成员从长到短排列，消除内存填充(padding)
struct CommandContext {
    std::vector<std::string_view> inputs; // 24 字节
    std::string_view output;              // 16 字节
    MragApp* app_instance;                // 8 字节
};

// 抽象命令接口
class Command {
public:
    virtual ~Command() = default;

    // 定义纯虚函数，供子类实现
    virtual void execute(const CommandContext& ctx) const = 0;
};

// 离线建库具体命令
class IngestCommand final : public Command {
public:
    void execute(const CommandContext& ctx) const override {
        // 将 string_view 转换为 string，传递给底层应用接口
        std::vector<std::string> paths;
        paths.reserve(ctx.inputs.size());
        for (auto sv : ctx.inputs) {
            paths.emplace_back(sv);
        }
        ctx.app_instance->buildKnowledgeBase(paths, std::string(ctx.output));
    }
};

// 在线问答具体命令
class ChatCommand final : public Command {
public:
    void execute(const CommandContext& ctx) const override {
        ctx.app_instance->chatLoop(std::string(ctx.output));
    }
};

// 参数解析函数：抛出异常处理非法输入，并返回包含唯一所有权的智能指针
std::unique_ptr<Command> parseArguments(const std::vector<std::string_view>& args, CommandContext& out_ctx) {
    if (args.size() < 3) {
        // 参数校验失败时使用 throw，不再通过错误码进行逻辑控制
        throw std::invalid_argument("参数数量不足。");
    }

    std::string_view mode = args[1];

    if (mode == "--ingest") {
        if (args.size() < 4) {
            throw std::invalid_argument("离线建库模式需要至少一个 <小说TXT路径> 和一个 <输出数据库路径>。");
        }
        for (size_t i = 2; i < args.size() - 1; ++i) {
            out_ctx.inputs.push_back(args[i]);
        }
        out_ctx.output = args.back();
        return std::make_unique<IngestCommand>();
    } 
    else if (mode == "--chat") {
        if (args.size() != 3) {
            throw std::invalid_argument("在线问答模式仅需要 <数据库路径>。");
        }
        out_ctx.output = args[2];
        return std::make_unique<ChatCommand>();
    }

    throw std::invalid_argument(std::string("未知的运行模式: ") + std::string(mode));
}

int main(int argc, char* argv[]) {
    // 1.初始化 RAII 管理的日志抑制器
    LlamaLoggerGuard log_guard;

    std::vector<std::string_view> args(argv, argv + argc);

    try {
        // 2.构建上下文
        CommandContext ctx{};

        // 解析命令时使用 unique_ptr 而不是裸指针，避免提前 return 内存泄漏
        std::unique_ptr<Command> cmd = parseArguments(args, ctx);

        // 3.初始化核心应用，并采用移动语义转移配置对象
        AppConfig config = AppConfig::load("config.json");
        MragApp app(std::move(config));
        ctx.app_instance = &app;

        // 4.执行多态调用
        cmd->execute(ctx);

    } catch (const std::invalid_argument& e) {
        // 捕获并处理用户输入异常
        std::println(stderr, "输入错误: {}", e.what());
        std::println(stderr, "正确用法:");
        std::println(stderr, "  {} --ingest <小说TXT路径1> [TXT路径2...] <输出数据库路径>", args[0]);
        std::println(stderr, "  {} --chat <数据库路径>", args[0]);
        return 1;
    } catch (const std::exception& e) {
        // 捕获其它运行时异常
        std::println(stderr, "发生致命错误: {}", e.what());
        return 2;
    }

    return 0;
}
