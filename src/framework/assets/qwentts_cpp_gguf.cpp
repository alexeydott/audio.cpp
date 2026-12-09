#include "engine/framework/assets/qwentts_cpp_gguf.h"

#include "engine/framework/assets/gguf_metadata.h"

#include <regex>
#include <stdexcept>
#include <unordered_map>

namespace engine::assets::qwentts_cpp {

bool is_file(const std::filesystem::path & path, const char * architecture) {
    if (!std::filesystem::is_regular_file(path) || path.extension() != ".gguf") return false;
    const GgufMetadata metadata(path);
    return metadata.has("general.architecture") && metadata.require_string("general.architecture") == architecture;
}

std::shared_ptr<const TensorSource> open_renamed(
    const std::filesystem::path & path, const transcribe_cpp::NameRules & rules) {
    auto source = open_tensor_source(path);
    std::unordered_map<std::string, std::string> routes;
    for (const auto & tensor : source->tensors()) {
        std::optional<std::string> hf_name;
        for (const auto & [pattern, replacement] : rules) {
            if (std::regex_match(tensor.name, pattern)) {
                hf_name = std::regex_replace(tensor.name, pattern, replacement);
                break;
            }
        }
        if (!hf_name) throw std::runtime_error("unsupported tensor in qwentts.cpp GGUF " + path.string() + ": " + tensor.name);
        routes.emplace(*hf_name, tensor.name);
    }
    return make_renamed_tensor_source(std::move(source), std::move(routes));
}

}  // namespace engine::assets::qwentts_cpp
