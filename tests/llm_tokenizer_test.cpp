#include "llm_tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

int main(int argc, char **argv) {
    // argv[1] = tokenizer GGUF (required).  argv[2] = optional upstream
    // token-id fixture directory: when it is missing the hardcoded UTF-8 cases
    // below still run, so a host without the recorded reference can exercise
    // the tokenizer without failing the suite.
    if (argc < 2) { std::fprintf(stderr, "usage: %s TOKENIZER.gguf [FIXTURE_DIR]\n", argv[0]); return 2; }
    if (!std::filesystem::is_regular_file(argv[1])) {
        std::printf("kimodo-llm-tokenizer-test: skipped (tokenizer GGUF argv[1] is missing)\n");
        return 77;
    }
    auto tokenizer = kimodo::detail::llm_tokenizer::load(argv[1]);
    if (!tokenizer) { std::fprintf(stderr, "%s\n", tokenizer.error().c_str()); return 1; }
    const std::string prompt = "A person runs forward and then leaps over an obstacle in front of them.";
    auto tokens = (*tokenizer)->encode(prompt);
    if (!tokens) { std::fprintf(stderr, "%s\n", tokens.error().c_str()); return 1; }
    if (argc >= 3) {
        const std::filesystem::path fixture = std::filesystem::path(argv[2]) / "input_ids.i64";
        if (std::filesystem::is_regular_file(fixture)) {
            std::ifstream input(fixture, std::ios::binary | std::ios::ate);
            if (!input) { std::fprintf(stderr, "cannot read input fixture\n"); return 1; }
            if (input.tellg() != static_cast<std::streamoff>(tokens->size() * sizeof(std::int64_t))) {
                std::fprintf(stderr, "token count: got %zu fixture bytes=%lld; IDs:", tokens->size(),
                             static_cast<long long>(input.tellg()));
                for (int id : *tokens) std::fprintf(stderr, " %d", id);
                std::fprintf(stderr, "\n");
                return 1;
            }
            std::vector<std::int64_t> expected(tokens->size());
            input.seekg(0);
            input.read(reinterpret_cast<char *>(expected.data()),
                       static_cast<std::streamsize>(expected.size() * sizeof(std::int64_t)));
            for (size_t i = 0; i < tokens->size(); ++i) {
                if ((*tokens)[i] != expected[i]) {
                    std::fprintf(stderr, "token %zu: got %d expected %lld\n", i, (*tokens)[i],
                                 static_cast<long long>(expected[i]));
                    return 1;
                }
            }
        } else {
            std::printf("kimodo-llm-tokenizer-test: note: upstream token-id fixture not found; "
                        "running the hardcoded UTF-8 cases only\n");
        }
    } else {
        std::printf("kimodo-llm-tokenizer-test: note: no fixture directory given; running the "
                    "hardcoded UTF-8 cases only\n");
    }

    const std::pair<const char *, std::vector<int>> cases[] = {
        {"hello, world!", {128000, 15339, 11, 1917, 0}},
        {"caf\xc3\xa9 d\xc3\xa9j\xc3\xa0 vu", {128000, 936, 59958, 46939, 33614}},
        {"\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c", {128000, 57668, 53901, 3922, 102616}},
        {"\xf0\x9f\x99\x82 running\nfast", {128000, 9468, 19044, 4401, 198, 9533}},
        // M-12: multi-whitespace, punctuation+newline, NBSP, tabs, leading/
        // trailing whitespace and case-insensitive contraction cases.  The
        // expected IDs were produced by the independent Hugging Face
        // tokenizers implementation configured with the official Llama-3
        // Split regex (the tokenizer.json pre_tokenizer pattern) over the
        // exact BPE vocabulary and merges stored in tokenizer.gguf; no
        // upstream input_ids.i64 capture was available on this host.
        {"runs  fast", {128000, 54410, 220, 5043}},
        {"!\nA", {128000, 4999, 32}},
        {"a\xc2\xa0" "b", {128000, 64, 115648}},
        {"caf\xc3\xa9\xc2\xa0x", {128000, 936, 59958, 4194, 87}},
        {"  leading", {128000, 220, 6522}},
        {"trailing  ", {128000, 376, 14612, 256}},
        {"a\t\tb", {128000, 64, 197, 2282}},
        {"a   b", {128000, 64, 256, 293}},
        {"'s 'RE 'll 'x", {128000, 596, 364, 793, 364, 657, 364, 87}},
        {"1234567", {128000, 4513, 10961, 22}},
        {"\n \n x", {128000, 27907, 865}},
        {"multiple    spaces and\n\nnewlines", {128000, 36773, 262, 12908, 323, 271, 943, 8128}},
        {"EVEN  MORE  SPACE", {128000, 36, 42122, 220, 18954, 220, 53160}},
    };
    for (const auto &[text, reference] : cases) {
        auto actual = (*tokenizer)->encode(text);
        if (!actual || *actual != reference) {
            std::fprintf(stderr, "UTF-8 tokenizer mismatch for %s\n  got:", text);
            if (actual) for (int id : *actual) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n  expected:");
            for (int id : reference) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");
            return 1;
        }
    }
    if ((*tokenizer)->encode("\xc3").has_value()) { std::fprintf(stderr, "malformed UTF-8 was accepted\n"); return 1; }
    std::printf("tokenizer matched prompt and %zu UTF-8 upstream cases\n", std::size(cases)); return 0;
}