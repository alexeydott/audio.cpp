#pragma once

#include "engine/community_models/audio8_tts/ar.h"
#include "engine/community_models/audio8_tts/codec.h"
#include "engine/community_models/audio8_tts/prompt_builder.h"
#include "engine/community_models/audio8_tts/tokenizer_text.h"

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace engine::models::audio8_tts {

struct Audio8TtsGenerationResult {
    runtime::AudioBuffer audio;
    Audio8TtsCodes codes;
};

class Audio8TtsGenerator {
public:
    Audio8TtsGenerator(
        std::shared_ptr<const Audio8TtsAssets> assets,
        std::unique_ptr<Audio8TtsDualARRuntime> ar,
        std::unique_ptr<Audio8TtsCodecRuntime> codec);
    ~Audio8TtsGenerator();

    Audio8TtsCodes encode_reference(const runtime::AudioBuffer & audio);
    Audio8TtsGenerationResult generate(
        const Audio8TtsRequest & request,
        const std::vector<Audio8TtsCodes> & reference_codes,
        const std::optional<Audio8TtsConversationTurn> & previous_turn,
        bool mem_saver);

    using AudioPieceCallback = std::function<void(runtime::AudioBuffer piece)>;
    // Same generation as generate(), but hands the audio to on_audio in pieces of chunk_frames codec frames
    // while the phrase is still being generated. The last generated frame of a phrase is the codec's terminal
    // click and is never emitted. result.audio is the concatenation of the pieces; result.codes is complete.
    Audio8TtsGenerationResult generate_frames(
        const Audio8TtsRequest & request,
        const std::vector<Audio8TtsCodes> & reference_codes,
        const std::optional<Audio8TtsConversationTurn> & previous_turn,
        bool mem_saver,
        int64_t chunk_frames,
        const AudioPieceCallback & on_audio);

private:
    std::shared_ptr<const Audio8TtsAssets> assets_;
    Audio8TtsTextTokenizer tokenizer_;
    Audio8TtsPromptBuilder prompt_builder_;
    std::unique_ptr<Audio8TtsDualARRuntime> ar_;
    std::unique_ptr<Audio8TtsCodecRuntime> codec_;
};

}  // namespace engine::models::audio8_tts
