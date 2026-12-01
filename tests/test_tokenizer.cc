// The native tokenizer must give the same ids as HuggingFace `tokenizers`.
// Needs a model's tokenizer.json; skipped without it. Run from the repository
// root. See tools/tokenizer_reference.py for the reference data.
#include "tokenizer/tokenizer.h"
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fish {
namespace {

const char* const kModelDir = "models/s2-pro-fp16";

struct Case {
    const char* name;
    const char* text;
    std::vector<int> ids;
};

class TokenizerTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (!std::filesystem::exists(std::string(kModelDir) + "/tokenizer.json")) return;
        tokenizer_ = std::make_unique<Tokenizer>();
        ASSERT_TRUE(tokenizer_->load(kModelDir));
    }
    static void TearDownTestSuite() { tokenizer_.reset(); }
    void SetUp() override {
        if (!tokenizer_) GTEST_SKIP() << kModelDir << "/tokenizer.json not found";
    }
    static std::unique_ptr<Tokenizer> tokenizer_;
};

std::unique_ptr<Tokenizer> TokenizerTest::tokenizer_;

TEST_F(TokenizerTest, MatchesHuggingFaceOnGoldenText) {
    const std::vector<Case> cases = {
#include "tokenizer_golden.inc"
    };
    for (const Case& c : cases)
        EXPECT_EQ(tokenizer_->encode_raw(c.text), c.ids) << c.name;
}

TEST_F(TokenizerTest, MatchesHuggingFaceOnCaseFile) {
    const char* path = std::getenv("FISH_TOKENIZER_CASES");
    if (!path) GTEST_SKIP() << "FISH_TOKENIZER_CASES is not set";
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file.good()) << path;
    int total = 0, different = 0;
    std::string line;
    while (std::getline(file, line)) {
        const auto j = nlohmann::json::parse(line);
        const std::string text = j.at("text").get<std::string>();
        ++total;
        if (tokenizer_->encode_raw(text) != j.at("ids").get<std::vector<int>>() &&
            ++different <= 5)
            ADD_FAILURE() << "differs on " << j.at("text").dump();
    }
    EXPECT_EQ(different, 0) << "of " << total;
    EXPECT_GT(total, 0);
}

}  // namespace
}  // namespace fish
