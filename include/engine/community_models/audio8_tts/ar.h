#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/community_models/audio8_tts/assets.h"
#include "engine/community_models/audio8_tts/types.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace engine::models::audio8_tts {

class Audio8TtsDualARRuntime {
public:
    Audio8TtsDualARRuntime(
        std::shared_ptr<const Audio8TtsAssets> assets,
        core::BackendConfig backend,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type);
    ~Audio8TtsDualARRuntime();

    // on_frame, when set, receives the codes of every generated frame (one per codebook) as soon as it is
    // sampled, including a trailing frame that generate() later drops when the phrase hit max_new_tokens.
    using FrameCallback = std::function<void(const std::vector<int32_t> & frame_codes)>;
    Audio8TtsCodes generate(
        const Audio8TtsPrompt & prompt,
        const Audio8TtsGenerationOptions & options,
        const FrameCallback & on_frame = {});
    void release_runtime_graphs();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::audio8_tts
