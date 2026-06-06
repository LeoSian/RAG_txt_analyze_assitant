#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <regex>

int main() {
    std::string filepath = "./novel.txt";
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Failed to open file." << std::endl;
        return 1;
    }
    std::cout << "File opened." << std::endl;
    std::string line;
    int count = 0;
    try {
        std::regex chapter_regex(R"(^(第.{1,20}[章节回卷]|Chapter\s+\d+))");
        std::cout << "Regex created." << std::endl;
        while (std::getline(file, line)) {
            count++;
            std::smatch match;
            if (std::regex_search(line, match, chapter_regex)) {
                // ...
            }
            if (count % 1000 == 0) std::cout << "Read " << count << " lines." << std::endl;
        }
        std::cout << "Finished reading lines. Total: " << count << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
    }
    return 0;
}
