#include "tokenizer/tokenizer.hpp"
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    const std::string path = argv[1];
    minfer::model::Tokenizer tokenizer(minfer::model::parse_gguf(path, 0, true).meta);
    std::ifstream input(path + ".inp"), output(path + ".out");
    if (!input || !output)
        return 2;
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    const std::string sep = "\n__ggml_vocab_test__\n";
    size_t start = 0, cases = 0;
    std::string row;
    while (std::getline(output, row)) {
        auto end = text.find(sep, start);
        std::istringstream ids(row);
        std::vector<uint32_t> expected;
        uint32_t token;
        while (ids >> token)
            expected.push_back(token);
        const auto actual = tokenizer.encode(text.substr(start, end - start), true);
        ++cases;
        if (actual != expected) {
            std::cerr << "token mismatch at case " << cases << "\n";
            return 1;
        }
        if (end == std::string::npos)
            break;
        start = end + sep.size();
    }
    std::cout << cases << " vocabulary cases\n";
    return cases == 50 ? 0 : 1;
}
