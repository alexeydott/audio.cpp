#include "engine/community_models/audio8_tts/generator.h"

#include "engine/framework/debug/profiler.h"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace engine::models::audio8_tts {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int64_t kDecodeGraphBucketFrames = 64;

}  // namespace

Audio8TtsGenerator::Audio8TtsGenerator(
    std::shared_ptr<const Audio8TtsAssets> assets,
    std::unique_ptr<Audio8TtsDualARRuntime> ar,
    std::unique_ptr<Audio8TtsCodecRuntime> codec)
    : assets_(std::move(assets)),
      tokenizer_(assets_),
      prompt_builder_(assets_, tokenizer_),
      ar_(std::move(ar)),
      codec_(std::move(codec)) {
    if (assets_ == nullptr || ar_ == nullptr || codec_ == nullptr) {
        throw std::runtime_error("Audio8 TTS generator requires assets, AR runtime, and codec runtime");
    }
}

Audio8TtsGenerator::~Audio8TtsGenerator() = default;

Audio8TtsCodes Audio8TtsGenerator::encode_reference(const runtime::AudioBuffer & audio) {
    auto codes = codec_->encode_reference(audio);
    codec_->release_encode_graph();
    return codes;
}

Audio8TtsGenerationResult Audio8TtsGenerator::generate(
    const Audio8TtsRequest & request,
    const std::vector<Audio8TtsCodes> & reference_codes,
    const std::optional<Audio8TtsConversationTurn> & previous_turn,
    bool mem_saver) {
    engine::debug::trace_log_scalar("audio8_tts.request.has_reference", !request.references.empty());
    engine::debug::trace_log_scalar("audio8_tts.request.reference_count", static_cast<int64_t>(request.references.size()));
    engine::debug::trace_log_scalar("audio8_tts.request.text_chars", static_cast<int64_t>(request.text.size()));
    engine::debug::trace_log_scalar("audio8_tts.request.has_previous_turn", previous_turn.has_value());
    engine::debug::trace_log_scalar("audio8_tts.sampler.seed", request.generation.seed);
    const auto prompt_start = Clock::now();
    const auto prompt = prompt_builder_.build(request, reference_codes, previous_turn);
    engine::debug::timing_log_scalar(
        "audio8_tts.prompt_build_ms",
        engine::debug::elapsed_ms(prompt_start, Clock::now()));

    const auto ar_start = Clock::now();
    Audio8TtsGenerationResult result;
    result.codes = ar_->generate(prompt, request.generation);
    engine::debug::trace_log_scalar("audio8_tts.generated.frames", result.codes.frames);
    engine::debug::trace_log_scalar("audio8_tts.generated.codebooks", result.codes.codebooks);
    engine::debug::timing_log_scalar(
        "audio8_tts.ar_generate_ms",
        engine::debug::elapsed_ms(ar_start, Clock::now()));

    const auto decode_start = Clock::now();
    result.audio = codec_->decode(result.codes);
    engine::debug::timing_log_scalar(
        "audio8_tts.codec_decode_ms",
        engine::debug::elapsed_ms(decode_start, Clock::now()));
    codec_->release_runtime_graphs();
    if (mem_saver) {
        ar_->release_runtime_graphs();
    }
    return result;
}

Audio8TtsGenerationResult Audio8TtsGenerator::generate_frames(
    const Audio8TtsRequest & request,
    const std::vector<Audio8TtsCodes> & reference_codes,
    const std::optional<Audio8TtsConversationTurn> & previous_turn,
    bool mem_saver,
    int64_t chunk_frames,
    const AudioPieceCallback & on_audio) {
    if (chunk_frames <= 0) {
        throw std::runtime_error("Audio8 TTS generate_frames requires chunk_frames > 0");
    }
    if (!on_audio) {
        throw std::runtime_error("Audio8 TTS generate_frames requires an audio callback");
    }
    engine::debug::trace_log_scalar("audio8_tts.request.has_reference", !request.references.empty());
    engine::debug::trace_log_scalar("audio8_tts.request.reference_count", static_cast<int64_t>(request.references.size()));
    engine::debug::trace_log_scalar("audio8_tts.request.text_chars", static_cast<int64_t>(request.text.size()));
    engine::debug::trace_log_scalar("audio8_tts.request.has_previous_turn", previous_turn.has_value());
    engine::debug::trace_log_scalar("audio8_tts.sampler.seed", request.generation.seed);
    const auto prompt = prompt_builder_.build(request, reference_codes, previous_turn);

    const int64_t codebooks = assets_->config.fast.num_codebooks;
    const int64_t frame_length = assets_->config.codec.frame_length;
    std::vector<int32_t> frame_major;
    int64_t emitted_frames = 0;
    Audio8TtsGenerationResult result;
    result.audio.sample_rate = assets_->config.codec.sample_rate;
    result.audio.channels = 1;

    const auto emit_prefix = [&](int64_t frames) {
        Audio8TtsCodes prefix;
        prefix.codebooks = codebooks;
        prefix.frames = frames;
        prefix.codes.resize(static_cast<size_t>(codebooks * frames));
        for (int64_t f = 0; f < frames; ++f) {
            for (int64_t cb = 0; cb < codebooks; ++cb) {
                prefix.codes[static_cast<size_t>(cb * frames + f)] = frame_major[static_cast<size_t>(f * codebooks + cb)];
            }
        }
        const int64_t graph_frames = ((frames + kDecodeGraphBucketFrames - 1) / kDecodeGraphBucketFrames) * kDecodeGraphBucketFrames;
        const auto decode_start = Clock::now();
        auto decoded = codec_->decode(prefix, graph_frames);
        engine::debug::timing_log_scalar(
            "audio8_tts.stream_decode_ms",
            engine::debug::elapsed_ms(decode_start, Clock::now()));
        // The codec is causal, so the first emitted_frames * frame_length samples of this decode are the ones
        // already sent; only the new tail goes out.
        runtime::AudioBuffer piece;
        piece.sample_rate = decoded.sample_rate;
        piece.channels = 1;
        piece.samples.assign(
            decoded.samples.begin() + static_cast<std::ptrdiff_t>(emitted_frames * frame_length),
            decoded.samples.end());
        result.audio.samples.insert(result.audio.samples.end(), piece.samples.begin(), piece.samples.end());
        emitted_frames = frames;
        on_audio(std::move(piece));
    };

    const auto ar_start = Clock::now();
    result.codes = ar_->generate(prompt, request.generation, [&](const std::vector<int32_t> & frame_codes) {
        frame_major.insert(frame_major.end(), frame_codes.begin(), frame_codes.end());
        // The newest frame is held back: when the phrase ends it is the terminal click and is dropped.
        const int64_t safe_frames = static_cast<int64_t>(frame_major.size()) / codebooks - 1;
        if (safe_frames - emitted_frames >= chunk_frames) {
            emit_prefix(safe_frames);
        }
    });
    engine::debug::trace_log_scalar("audio8_tts.generated.frames", result.codes.frames);
    engine::debug::trace_log_scalar("audio8_tts.generated.codebooks", result.codes.codebooks);
    engine::debug::timing_log_scalar(
        "audio8_tts.ar_generate_ms",
        engine::debug::elapsed_ms(ar_start, Clock::now()));

    const int64_t total_frames = static_cast<int64_t>(frame_major.size()) / codebooks;
    if (total_frames == 0) {
        throw std::runtime_error("Audio8 TTS generated no frames");
    }
    if (total_frames - 1 > emitted_frames) {
        emit_prefix(total_frames - 1);
    }
    codec_->release_runtime_graphs();
    if (mem_saver) {
        ar_->release_runtime_graphs();
    }
    return result;
}

}  // namespace engine::models::audio8_tts
