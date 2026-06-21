#include "mragapp.h"
#include <iostream>
#include <print>
#include <string_view>
#include <vector>
#include <memory>
#include <stdexcept>
#include <llama.h> // 要调用 llama_log_set，必须包含这个头文件

// 空的日志回调：什么都不做，用来把 llama.cpp 自带的底层日志屏蔽掉，只留我自己打印的信息
static void silent_llama_log_callback(ggml_log_level level, const char *text, void *user_data)
{
    // 这三个参数我用不到，转成 void 告诉编译器"我故意不用"，免得报警告
    static_cast<void>(level);
    static_cast<void>(text);
    static_cast<void>(user_data);
}

// 日志开关(RAII)：一创建就把底层日志关掉，全程保持安静
class LlamaLoggerGuard final
{
public:
    // 构造时就注册空回调，把日志关掉
    LlamaLoggerGuard()
    {
        llama_log_set(silent_llama_log_callback, nullptr);
    }

    // 析构标 noexcept，别让异常跑出来
    ~LlamaLoggerGuard() noexcept
    {
    }

    // 这个守卫全局只该有一份，禁止复制和移动
    LlamaLoggerGuard(const LlamaLoggerGuard &) = delete;
    LlamaLoggerGuard &operator=(const LlamaLoggerGuard &) = delete;
    LlamaLoggerGuard(LlamaLoggerGuard &&) = delete;
    LlamaLoggerGuard &operator=(LlamaLoggerGuard &&) = delete;
};

// 命令执行时要用的上下文；成员从大到小排，少点内存填充
struct CommandContext
{
    std::vector<std::string_view> inputs; // 输入的 txt 路径
    std::string_view output;              // 输出的 db 路径
    MragApp *app_instance;                // 指向干活的 App
};

// 命令的抽象基类：定一个统一的 execute 接口，两种模式各自去实现
class Command
{
public:
    virtual ~Command() = default;

    // 纯虚函数，子类必须实现
    virtual void execute(const CommandContext &ctx) const = 0;
};

// 建库命令：把 txt 路径整理好，交给 App 去建库
class IngestCommand final : public Command
{
public:
    void execute(const CommandContext &ctx) const override
    {
        // string_view 转成 string 再传下去
        std::vector<std::string> paths;
        paths.reserve(ctx.inputs.size());
        for (auto sv : ctx.inputs)
        {
            paths.emplace_back(sv);
        }
        ctx.app_instance->buildKnowledgeBase(paths, std::string(ctx.output));
    }
};

// 问答命令：直接让 App 进入问答循环
class ChatCommand final : public Command
{
public:
    void execute(const CommandContext &ctx) const override
    {
        ctx.app_instance->chatLoop(std::string(ctx.output));
    }
};

// 解析命令行参数：看是 --ingest 还是 --chat，参数不对就抛异常，返回对应的命令对象
std::unique_ptr<Command> parseArguments(const std::vector<std::string_view> &args, CommandContext &out_ctx)
{
    if (args.size() < 3)
    {
        // 参数不够，直接抛异常，不用错误码
        throw std::invalid_argument("参数数量不足。");
    }

    std::string_view mode = args[1];

    if (mode == "--ingest")
    {
        if (args.size() < 4)
        {
            throw std::invalid_argument("离线建库模式需要至少一个 <小说TXT路径> 和一个 <输出数据库路径>。");
        }
        // 中间的都是输入 txt，最后一个是输出 db
        for (size_t i = 2; i < args.size() - 1; ++i)
        {
            out_ctx.inputs.push_back(args[i]);
        }
        out_ctx.output = args.back();
        return std::make_unique<IngestCommand>();
    }
    else if (mode == "--chat")
    {
        if (args.size() != 3)
        {
            throw std::invalid_argument("在线问答模式仅需要 <数据库路径>。");
        }
        out_ctx.output = args[2];
        return std::make_unique<ChatCommand>();
    }

    throw std::invalid_argument(std::string("未知的运行模式: ") + std::string(mode));
}

// 主函数：程序入口
int main(int argc, char *argv[])
{
    // 1. 先开日志守卫，把底层日志关掉
    LlamaLoggerGuard log_guard;

    std::vector<std::string_view> args(argv, argv + argc);

    try
    {
        // 2. 准备上下文
        CommandContext ctx{};

        // 用 unique_ptr 接管命令对象，中途 return 也不会泄漏
        std::unique_ptr<Command> cmd = parseArguments(args, ctx);

        // 3. 读配置、建 App，用 move 把配置转进去
        AppConfig config = AppConfig::load("config.json");
        MragApp app(std::move(config));
        ctx.app_instance = &app;

        // 4. 执行命令(多态调用)
        cmd->execute(ctx);
    }
    catch (const std::invalid_argument &e)
    {
        // 用户输入错误：提示正确用法
        std::println(stderr, "输入错误: {}", e.what());
        std::println(stderr, "正确用法:");
        std::println(stderr, "  {} --ingest <小说TXT路径1> [TXT路径2...] <输出数据库路径>", args[0]);
        std::println(stderr, "  {} --chat <数据库路径>", args[0]);
        return 1;
    }
    catch (const std::exception &e)
    {
        // 其它运行时错误
        std::println(stderr, "发生致命错误: {}", e.what());
        return 2;
    }

    return 0;
}
