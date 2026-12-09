#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/assets/transcribe_cpp_gguf.h"

#include <filesystem>
#include <memory>

// qwentts.cpp writes Qwen3-TTS as two GGUF files: the talker (talker, code predictor, speaker encoder, text
// tokenizer) with general.architecture "qwen3-tts", and the 12 Hz codec with "qwen3-tts-tokenizer". Tensors carry
// qwentts.cpp's own names and the codebooks are stored divided out. These helpers let the Qwen3-TTS model load such
// files in place of a package; the model supplies the name rules.
namespace engine::assets::qwentts_cpp {

inline constexpr const char * kTalkerArchitecture = "qwen3-tts";
inline constexpr const char * kCodecArchitecture = "qwen3-tts-tokenizer";

// A qwentts.cpp GGUF of this general.architecture.
bool is_file(const std::filesystem::path & path, const char * architecture);

// The file's tensors under their Hugging Face names; a tensor no rule names is an error, not skipped.
std::shared_ptr<const TensorSource> open_renamed(
    const std::filesystem::path & path, const transcribe_cpp::NameRules & rules);

}  // namespace engine::assets::qwentts_cpp
