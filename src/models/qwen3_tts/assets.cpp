#include "engine/models/qwen3_tts/assets.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/qwentts_cpp_gguf.h"
#include "engine/framework/assets/weight_adapter.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/options.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace engine::models::qwen3_tts {
namespace json = engine::io::json;
namespace {

Qwen3TTSVariant parse_variant(const std::string & value) {
    if (value == "base") {
        return Qwen3TTSVariant::Base;
    }
    if (value == "voice_design") {
        return Qwen3TTSVariant::VoiceDesign;
    }
    if (value == "custom_voice") {
        return Qwen3TTSVariant::CustomVoice;
    }
    throw std::runtime_error("Qwen3 TTS unsupported tts_model_type: " + value);
}

Qwen3TTSCodePredictorConfig parse_code_predictor_config(const json::Value & value) {
    Qwen3TTSCodePredictorConfig config;
    config.hidden_size = json::require_i64(value, "hidden_size");
    config.intermediate_size = json::require_i64(value, "intermediate_size");
    config.num_hidden_layers = json::require_i64(value, "num_hidden_layers");
    config.num_attention_heads = json::require_i64(value, "num_attention_heads");
    config.num_key_value_heads = json::require_i64(value, "num_key_value_heads");
    config.head_dim = json::optional_i64(value, "head_dim", config.hidden_size / config.num_attention_heads);
    config.vocab_size = json::require_i64(value, "vocab_size");
    config.rms_norm_eps = json::optional_f32(value, "rms_norm_eps", config.rms_norm_eps);
    config.rope_theta = json::optional_f32(value, "rope_theta", config.rope_theta);
    return config;
}

Qwen3TTSTalkerConfig parse_talker_config(const json::Value & value) {
    Qwen3TTSTalkerConfig config;
    config.max_position_embeddings = json::optional_i64(value, "max_position_embeddings", config.max_position_embeddings);
    config.hidden_size = json::require_i64(value, "hidden_size");
    config.text_hidden_size = json::require_i64(value, "text_hidden_size");
    config.text_vocab_size = json::require_i64(value, "text_vocab_size");
    config.intermediate_size = json::require_i64(value, "intermediate_size");
    config.num_hidden_layers = json::require_i64(value, "num_hidden_layers");
    config.num_attention_heads = json::require_i64(value, "num_attention_heads");
    config.num_key_value_heads = json::require_i64(value, "num_key_value_heads");
    config.head_dim = json::optional_i64(value, "head_dim", config.hidden_size / config.num_attention_heads);
    config.num_code_groups = json::require_i64(value, "num_code_groups");
    config.vocab_size = json::require_i64(value, "vocab_size");
    config.codec_bos_id = json::require_i64(value, "codec_bos_id");
    config.codec_eos_token_id = json::require_i64(value, "codec_eos_token_id");
    config.codec_think_id = json::require_i64(value, "codec_think_id");
    config.codec_nothink_id = json::require_i64(value, "codec_nothink_id");
    config.codec_pad_id = json::require_i64(value, "codec_pad_id");
    config.codec_think_bos_id = json::require_i64(value, "codec_think_bos_id");
    config.codec_think_eos_id = json::require_i64(value, "codec_think_eos_id");
    const auto * language_ids = value.find("codec_language_id");
    if (language_ids != nullptr) {
        for (const auto & [name, id] : language_ids->as_object()) {
            config.codec_language_id.emplace(name, id.as_i64());
        }
    }
    const auto * speaker_ids = value.find("spk_id");
    if (speaker_ids != nullptr) {
        for (const auto & [name, id] : speaker_ids->as_object()) {
            config.speaker_id.emplace(name, id.as_i64());
        }
    }
    const auto * speaker_dialects = value.find("spk_is_dialect");
    if (speaker_dialects != nullptr) {
        for (const auto & [name, dialect] : speaker_dialects->as_object()) {
            if (dialect.is_bool()) {
                if (dialect.as_bool()) {
                    throw std::runtime_error("Qwen3 TTS speaker dialect must be false or a string for speaker: " + name);
                }
                config.speaker_dialect.emplace(name, std::nullopt);
            } else if (dialect.is_string()) {
                config.speaker_dialect.emplace(name, dialect.as_string());
            } else {
                throw std::runtime_error("Qwen3 TTS speaker dialect must be false or a string for speaker: " + name);
            }
        }
    }
    config.rms_norm_eps = json::optional_f32(value, "rms_norm_eps", config.rms_norm_eps);
    config.rope_theta = json::optional_f32(value, "rope_theta", config.rope_theta);
    return config;
}

Qwen3TTSSpeechTokenizerConfig parse_speech_tokenizer_config(const json::Value & value) {
    Qwen3TTSSpeechTokenizerConfig config;
    config.model_type = json::require_string(value, "model_type");
    config.input_sample_rate = static_cast<int>(json::require_i64(value, "input_sample_rate"));
    config.output_sample_rate = static_cast<int>(json::require_i64(value, "output_sample_rate"));
    const auto & decoder = value.require("decoder_config");
    config.num_quantizers = json::require_i64(decoder, "num_quantizers");
    config.codebook_size = json::require_i64(decoder, "codebook_size");
    config.semantic_codebook_size = json::require_i64(decoder, "semantic_codebook_size");
    return config;
}

Qwen3TTSEcapaTdnnEncoderConfig parse_speaker_encoder_config(const json::Value & value) {
    Qwen3TTSEcapaTdnnEncoderConfig config;
    config.embedding_dim = json::optional_i64(value, "enc_dim", 1024);
    config.sample_rate = static_cast<int>(json::optional_i64(value, "sample_rate", 24000));
    return config;
}

int64_t parse_generation_max_new_tokens(const assets::ResourceBundle & resources) {
    const auto generation = resources.parse_json("generation_config");
    return json::optional_i64(generation, "max_new_tokens", 2048);
}

Qwen3TTSConfig parse_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("config");
    Qwen3TTSConfig config;
    config.tts_model_type = json::require_string(root, "tts_model_type");
    config.variant = parse_variant(config.tts_model_type);
    config.tts_model_size = json::require_string(root, "tts_model_size");
    config.tokenizer_type = json::require_string(root, "tokenizer_type");
    config.max_new_tokens = parse_generation_max_new_tokens(resources);
    config.talker = parse_talker_config(root.require("talker_config"));
    config.code_predictor = parse_code_predictor_config(root.require("talker_config").require("code_predictor_config"));
    config.speech_tokenizer = parse_speech_tokenizer_config(resources.parse_json("speech_tokenizer_config"));
    config.tts_bos_token_id = json::require_i64(root, "tts_bos_token_id");
    config.tts_eos_token_id = json::require_i64(root, "tts_eos_token_id");
    config.tts_pad_token_id = json::require_i64(root, "tts_pad_token_id");
    config.has_speaker_encoder = root.find("speaker_encoder_config") != nullptr;
    if (config.has_speaker_encoder) {
        config.speaker_encoder = parse_speaker_encoder_config(root.require("speaker_encoder_config"));
    }
    return config;
}

void validate_config(const Qwen3TTSConfig & config) {
    if (config.tokenizer_type != "qwen3_tts_tokenizer_12hz") {
        throw std::runtime_error("Qwen3 TTS currently supports qwen3_tts_tokenizer_12hz");
    }
    if (config.variant == Qwen3TTSVariant::Base && !config.has_speaker_encoder) {
        throw std::runtime_error("Qwen3 base TTS model must provide speaker_encoder_config for voice clone");
    }
    if (config.variant == Qwen3TTSVariant::CustomVoice && config.talker.speaker_id.empty()) {
        throw std::runtime_error("Qwen3 custom voice model must provide speaker ids");
    }
    if (config.speech_tokenizer.model_type != "qwen3_tts_tokenizer_12hz") {
        throw std::runtime_error("Qwen3 TTS speech tokenizer must be qwen3_tts_tokenizer_12hz");
    }
}

// qwentts.cpp names of the talker file, in the Hugging Face names the loaders read.
assets::transcribe_cpp::NameRules talker_file_rules() {
    const std::vector<std::pair<std::string, std::string>> table = {
        {R"(^talker\.codec_embd\.weight$)", "talker.model.codec_embedding.weight"},
        {R"(^talker\.text_embd\.weight$)", "talker.model.text_embedding.weight"},
        {R"(^talker\.output_norm\.weight$)", "talker.model.norm.weight"},
        {R"(^talker\.codec_head\.weight$)", "talker.codec_head.weight"},
        {R"(^talker\.text_proj\.fc([12])\.(weight|bias)$)", "talker.text_projection.linear_fc$1.$2"},
        {R"(^code_pred\.codec_embd\.(\d+)\.weight$)", "talker.code_predictor.model.codec_embedding.$1.weight"},
        {R"(^code_pred\.lm_head\.(\d+)\.weight$)", "talker.code_predictor.lm_head.$1.weight"},
        {R"(^code_pred\.output_norm\.weight$)", "talker.code_predictor.model.norm.weight"},
        {R"(^code_pred\.mtp_proj\.(weight|bias)$)", "talker.code_predictor.small_to_mtp_projection.$1"},
        {R"(^talker\.blk\.(\d+)\.attn_norm\.weight$)", "talker.model.layers.$1.input_layernorm.weight"},
        {R"(^talker\.blk\.(\d+)\.ffn_norm\.weight$)", "talker.model.layers.$1.post_attention_layernorm.weight"},
        {R"(^talker\.blk\.(\d+)\.attn_([qkv])\.weight$)", "talker.model.layers.$1.self_attn.$2_proj.weight"},
        {R"(^talker\.blk\.(\d+)\.attn_output\.weight$)", "talker.model.layers.$1.self_attn.o_proj.weight"},
        {R"(^talker\.blk\.(\d+)\.attn_([qk])_norm\.weight$)", "talker.model.layers.$1.self_attn.$2_norm.weight"},
        {R"(^talker\.blk\.(\d+)\.ffn_(gate|up|down)\.weight$)", "talker.model.layers.$1.mlp.$2_proj.weight"},
        {R"(^code_pred\.blk\.(\d+)\.attn_norm\.weight$)", "talker.code_predictor.model.layers.$1.input_layernorm.weight"},
        {R"(^code_pred\.blk\.(\d+)\.ffn_norm\.weight$)", "talker.code_predictor.model.layers.$1.post_attention_layernorm.weight"},
        {R"(^code_pred\.blk\.(\d+)\.attn_([qkv])\.weight$)", "talker.code_predictor.model.layers.$1.self_attn.$2_proj.weight"},
        {R"(^code_pred\.blk\.(\d+)\.attn_output\.weight$)", "talker.code_predictor.model.layers.$1.self_attn.o_proj.weight"},
        {R"(^code_pred\.blk\.(\d+)\.attn_([qk])_norm\.weight$)", "talker.code_predictor.model.layers.$1.self_attn.$2_norm.weight"},
        {R"(^code_pred\.blk\.(\d+)\.ffn_(gate|up|down)\.weight$)", "talker.code_predictor.model.layers.$1.mlp.$2_proj.weight"},
        {R"(^spk_enc\.conv0\.(weight|bias)$)", "speaker_encoder.blocks.0.conv.$1"},
        {R"(^spk_enc\.asp\.conv\.(weight|bias)$)", "speaker_encoder.asp.conv.$1"},
        {R"(^spk_enc\.asp\.tdnn\.(weight|bias)$)", "speaker_encoder.asp.tdnn.conv.$1"},
        {R"(^spk_enc\.mfa\.(weight|bias)$)", "speaker_encoder.mfa.conv.$1"},
        {R"(^spk_enc\.fc\.(weight|bias)$)", "speaker_encoder.fc.$1"},
        {R"(^spk_enc\.blk\.(\d+)\.res2net\.(\d+)\.(weight|bias)$)", "speaker_encoder.blocks.$1.res2net_block.blocks.$2.conv.$3"},
        {R"(^spk_enc\.blk\.(\d+)\.se\.(conv[12])\.(weight|bias)$)", "speaker_encoder.blocks.$1.se_block.$2.$3"},
        {R"(^spk_enc\.blk\.(\d+)\.(tdnn[12])\.(weight|bias)$)", "speaker_encoder.blocks.$1.$2.conv.$3"},
    };
    std::vector<std::pair<const char *, const char *>> view;
    view.reserve(table.size());
    for (const auto & [pattern, replacement] : table) view.emplace_back(pattern.c_str(), replacement.c_str());
    return assets::transcribe_cpp::compile_rules(view);
}

// qwentts.cpp names of the codec file. A codebook is stored divided out, read as ".embedding"/".embed".
assets::transcribe_cpp::NameRules codec_file_rules() {
    const std::string tfm = "^tok_dec\\.pre_tfm\\.blk\\.(\\d+)\\.";
    const std::string enc = "^tok_enc\\.blk\\.(\\d+)\\.";
    const std::string dec_res = "^tok_dec\\.dec\\.([1-4])\\.res\\.";
    const std::vector<std::pair<std::string, std::string>> table = {
        {R"(^tok_dec\.vq_(first|rest)\.output_proj\.weight$)", "decoder.quantizer.rvq_$1.output_proj.weight"},
        {R"(^tok_dec\.vq_(first|rest)\.(\d+)\.codebook$)", "decoder.quantizer.rvq_$1.vq.layers.$2._codebook.embedding"},
        {R"(^tok_dec\.pre_conv\.(weight|bias)$)", "decoder.pre_conv.conv.$1"},
        {R"(^tok_dec\.pre_tfm\.(input_proj|output_proj)\.(weight|bias)$)", "decoder.pre_transformer.$1.$2"},
        {R"(^tok_dec\.pre_tfm\.norm\.weight$)", "decoder.pre_transformer.norm.weight"},
        {tfm + R"(attn_norm\.weight$)", "decoder.pre_transformer.layers.$1.input_layernorm.weight"},
        {tfm + R"(ffn_norm\.weight$)", "decoder.pre_transformer.layers.$1.post_attention_layernorm.weight"},
        {tfm + R"(attn_([qkv])\.weight$)", "decoder.pre_transformer.layers.$1.self_attn.$2_proj.weight"},
        {tfm + R"(attn_output\.weight$)", "decoder.pre_transformer.layers.$1.self_attn.o_proj.weight"},
        {tfm + R"(ffn_(gate|up|down)\.weight$)", "decoder.pre_transformer.layers.$1.mlp.$2_proj.weight"},
        {tfm + R"(attn_scale$)", "decoder.pre_transformer.layers.$1.self_attn_layer_scale.scale"},
        {tfm + R"(ffn_scale$)", "decoder.pre_transformer.layers.$1.mlp_layer_scale.scale"},
        {R"(^tok_dec\.upsample\.(\d+)\.conv\.(weight|bias)$)", "decoder.upsample.$1.0.conv.$2"},
        {R"(^tok_dec\.upsample\.(\d+)\.dwconv\.(weight|bias)$)", "decoder.upsample.$1.1.dwconv.conv.$2"},
        {R"(^tok_dec\.upsample\.(\d+)\.norm\.(weight|bias)$)", "decoder.upsample.$1.1.norm.$2"},
        {R"(^tok_dec\.upsample\.(\d+)\.(pwconv[12])\.(weight|bias)$)", "decoder.upsample.$1.1.$2.$3"},
        {R"(^tok_dec\.upsample\.(\d+)\.gamma$)", "decoder.upsample.$1.1.gamma"},
        {R"(^tok_dec\.dec\.([06])\.conv\.(weight|bias)$)", "decoder.decoder.$1.conv.$2"},
        {R"(^tok_dec\.dec\.5\.snake\.(alpha|beta)$)", "decoder.decoder.5.$1"},
        {R"(^tok_dec\.dec\.([1-4])\.snake\.(alpha|beta)$)", "decoder.decoder.$1.block.0.$2"},
        {R"(^tok_dec\.dec\.([1-4])\.conv_t\.(weight|bias)$)", "decoder.decoder.$1.block.1.conv.$2"},
        {dec_res + R"(0\.(act[12])\.(alpha|beta)$)", "decoder.decoder.$1.block.2.$2.$3"},
        {dec_res + R"(1\.(act[12])\.(alpha|beta)$)", "decoder.decoder.$1.block.3.$2.$3"},
        {dec_res + R"(2\.(act[12])\.(alpha|beta)$)", "decoder.decoder.$1.block.4.$2.$3"},
        {dec_res + R"(0\.(conv[12])\.(weight|bias)$)", "decoder.decoder.$1.block.2.$2.conv.$3"},
        {dec_res + R"(1\.(conv[12])\.(weight|bias)$)", "decoder.decoder.$1.block.3.$2.conv.$3"},
        {dec_res + R"(2\.(conv[12])\.(weight|bias)$)", "decoder.decoder.$1.block.4.$2.conv.$3"},
        {R"(^tok_enc\.conv\.(\d+)\.(weight|bias)$)", "encoder.encoder.layers.$1.conv.$2"},
        {R"(^tok_enc\.res\.(\d+)\.blk\.(\d+)\.(weight|bias)$)", "encoder.encoder.layers.$1.block.$2.conv.$3"},
        {enc + R"(attn_norm\.(weight|bias)$)", "encoder.encoder_transformer.layers.$1.input_layernorm.$2"},
        {enc + R"(ffn_norm\.(weight|bias)$)", "encoder.encoder_transformer.layers.$1.post_attention_layernorm.$2"},
        {enc + R"(attn_([qkv])\.weight$)", "encoder.encoder_transformer.layers.$1.self_attn.$2_proj.weight"},
        {enc + R"(attn_output\.weight$)", "encoder.encoder_transformer.layers.$1.self_attn.o_proj.weight"},
        {enc + R"(ffn_up\.weight$)", "encoder.encoder_transformer.layers.$1.mlp.fc1.weight"},
        {enc + R"(ffn_down\.weight$)", "encoder.encoder_transformer.layers.$1.mlp.fc2.weight"},
        {enc + R"(attn_scale$)", "encoder.encoder_transformer.layers.$1.self_attn_layer_scale.scale"},
        {enc + R"(ffn_scale$)", "encoder.encoder_transformer.layers.$1.mlp_layer_scale.scale"},
        {R"(^tok_enc\.downsample\.(weight|bias)$)", "encoder.downsample.conv.$1"},
        {R"(^tok_enc\.vq_(semantic|acoustic)\.(input_proj|output_proj)\.weight$)",
            "encoder.quantizer.$1_residual_vector_quantizer.$2.weight"},
        {R"(^tok_enc\.vq_(semantic|acoustic)\.(\d+)\.codebook$)",
            "encoder.quantizer.$1_residual_vector_quantizer.layers.$2.codebook.embed"},
    };
    std::vector<std::pair<const char *, const char *>> view;
    view.reserve(table.size());
    for (const auto & [pattern, replacement] : table) view.emplace_back(pattern.c_str(), replacement.c_str());
    return assets::transcribe_cpp::compile_rules(view);
}

// The one codec GGUF beside the talker file.
std::filesystem::path find_codec_file(const std::filesystem::path & talker_path) {
    std::vector<std::filesystem::path> found;
    for (const auto & candidate : engine::assets::directory_gguf_files(talker_path.parent_path())) {
        if (candidate != talker_path &&
            engine::assets::qwentts_cpp::is_file(candidate, engine::assets::qwentts_cpp::kCodecArchitecture)) {
            found.push_back(candidate);
        }
    }
    if (found.size() != 1) {
        throw std::runtime_error(
            "Qwen3 TTS talker GGUF " + talker_path.string() + " needs exactly one qwentts.cpp codec GGUF (qwen3-tts-tokenizer) beside it, found " +
            std::to_string(found.size()));
    }
    return found.front();
}

std::shared_ptr<const Qwen3TTSAssets> load_qwentts_cpp_assets(const std::filesystem::path & path) {
    const auto fail = [&](const std::string & what) -> std::runtime_error {
        return std::runtime_error("qwentts.cpp Qwen3 TTS GGUF " + what + ": " + path.string());
    };
    const assets::GgufMetadata m(path);
    auto out = std::make_shared<Qwen3TTSAssets>();
    out->qwentts_cpp = true;
    auto & config = out->config;
    config.tokenizer_type = m.require_string("qwen3-tts.tokenizer_type");
    config.tts_model_size = m.require_string("qwen3-tts.model_size");
    config.tts_model_type = m.require_string("qwen3-tts.model_type");
    config.variant = parse_variant(config.tts_model_type);
    if (config.variant != Qwen3TTSVariant::Base) throw fail("is not a Base checkpoint");
    config.max_new_tokens = m.has("generation.max_new_tokens") ? m.require_int("generation.max_new_tokens") : 2048;

    const auto section = m.require_int_array("qwen3-tts.talker.rope.mrope_section");
    if (section != std::vector<int64_t>{24, 20, 20} || !m.require_bool("qwen3-tts.talker.mrope_interleaved")) {
        throw fail("has a multimodal RoPE layout audio.cpp does not compute");
    }
    auto & talker = config.talker;
    talker.num_code_groups = m.require_int("qwen3-tts.num_code_groups");
    talker.hidden_size = m.require_int("qwen3-tts.talker.embedding_length");
    talker.intermediate_size = m.require_int("qwen3-tts.talker.feed_forward_length");
    talker.num_hidden_layers = m.require_int("qwen3-tts.talker.block_count");
    talker.num_attention_heads = m.require_int("qwen3-tts.talker.attention.head_count");
    talker.num_key_value_heads = m.require_int("qwen3-tts.talker.attention.head_count_kv");
    talker.head_dim = m.require_int("qwen3-tts.talker.attention.key_length");
    talker.vocab_size = m.require_int("qwen3-tts.talker.vocab_size");
    talker.text_vocab_size = m.require_int("qwen3-tts.talker.text_vocab_size");
    talker.text_hidden_size = m.require_int("qwen3-tts.talker.text_hidden_size");
    talker.max_position_embeddings = m.require_int("qwen3-tts.talker.context_length");
    talker.rope_theta = m.require_f32("qwen3-tts.talker.rope.freq_base");
    talker.rms_norm_eps = m.require_f32("qwen3-tts.talker.attention.layer_norm_rms_epsilon");
    talker.codec_pad_id = m.require_int("qwen3-tts.codec.pad_id");
    talker.codec_bos_id = m.require_int("qwen3-tts.codec.bos_id");
    talker.codec_eos_token_id = m.require_int("qwen3-tts.codec.eos_id");
    talker.codec_think_id = m.require_int("qwen3-tts.codec.think_id");
    talker.codec_nothink_id = m.require_int("qwen3-tts.codec.nothink_id");
    talker.codec_think_bos_id = m.require_int("qwen3-tts.codec.think_bos_id");
    talker.codec_think_eos_id = m.require_int("qwen3-tts.codec.think_eos_id");
    const auto language_names = m.require_string_array("qwen3-tts.codec.language_names");
    const auto language_ids = m.require_int_array("qwen3-tts.codec.language_ids");
    if (language_names.size() != language_ids.size()) throw fail("has language names and ids of different lengths");
    for (size_t i = 0; i < language_names.size(); ++i) talker.codec_language_id.emplace(language_names[i], language_ids[i]);

    auto & predictor = config.code_predictor;
    predictor.hidden_size = m.require_int("qwen3-tts.code_pred.embedding_length");
    predictor.intermediate_size = m.require_int("qwen3-tts.code_pred.feed_forward_length");
    predictor.num_hidden_layers = m.require_int("qwen3-tts.code_pred.block_count");
    predictor.num_attention_heads = m.require_int("qwen3-tts.code_pred.attention.head_count");
    predictor.num_key_value_heads = m.require_int("qwen3-tts.code_pred.attention.head_count_kv");
    predictor.head_dim = m.require_int("qwen3-tts.code_pred.attention.key_length");
    predictor.vocab_size = m.require_int("qwen3-tts.code_pred.vocab_size");
    predictor.rope_theta = m.require_f32("qwen3-tts.code_pred.rope.freq_base");
    predictor.rms_norm_eps = m.require_f32("qwen3-tts.code_pred.attention.layer_norm_rms_epsilon");

    config.tts_bos_token_id = m.require_int("qwen3-tts.text.tts_bos_id");
    config.tts_eos_token_id = m.require_int("qwen3-tts.text.tts_eos_id");
    config.tts_pad_token_id = m.require_int("qwen3-tts.text.tts_pad_id");
    config.has_speaker_encoder = m.has("qwen3-tts.spk_enc.embedding_length");
    if (config.has_speaker_encoder) {
        config.speaker_encoder.embedding_dim = m.require_int("qwen3-tts.spk_enc.embedding_length");
        config.speaker_encoder.sample_rate = static_cast<int>(m.require_int("qwen3-tts.spk_enc.sample_rate"));
    }

    if (m.require_string("tokenizer.ggml.model") != "gpt2") throw fail("has a text tokenizer that is not byte-level BPE");
    tokenizers::LlamaBpeGgufVocabulary vocabulary;
    vocabulary.tokens = m.require_string_array("tokenizer.ggml.tokens");
    vocabulary.merges = m.require_string_array("tokenizer.ggml.merges");
    for (const auto type : m.require_int_array("tokenizer.ggml.token_type")) {
        vocabulary.token_types.push_back(static_cast<int32_t>(type));
    }
    if (static_cast<int64_t>(vocabulary.tokens.size()) > talker.text_vocab_size) {
        throw fail("has more text tokens than its text embedding rows");
    }
    out->text_vocabulary = std::move(vocabulary);

    const auto codec_path = find_codec_file(path);
    const assets::GgufMetadata c(codec_path);
    constexpr const char * kCodec = "qwen3-tts-tokenizer.";
    const auto codec_int = [&](const char * key) { return c.require_int((std::string(kCodec) + key).c_str()); };
    const auto codec_f32 = [&](const char * key) { return c.require_f32((std::string(kCodec) + key).c_str()); };
    const auto codec_ints = [&](const char * key) { return c.require_int_array((std::string(kCodec) + key).c_str()); };
    if (codec_int("encoder_valid_num_quantizers") != 16) throw fail("has a codec of an unsupported quantizer count");
    auto & decoder = out->speech_decoder_config;
    decoder.codebook_size = codec_int("decoder.codebook_size");
    decoder.codebook_dim = codec_int("decoder.codebook_dim");
    decoder.latent_dim = codec_int("decoder.latent_dim");
    decoder.hidden_size = codec_int("decoder.hidden_size");
    decoder.intermediate_size = codec_int("decoder.intermediate_size");
    decoder.decoder_dim = codec_int("decoder.decoder_dim");
    decoder.num_heads = codec_int("decoder.num_attention_heads");
    decoder.num_kv_heads = codec_int("decoder.num_key_value_heads");
    decoder.num_layers = codec_int("decoder.num_hidden_layers");
    decoder.num_quantizers = codec_int("decoder.num_quantizers");
    decoder.num_semantic_quantizers = codec_int("decoder.num_semantic_quantizers");
    decoder.sliding_window = codec_int("decoder.sliding_window");
    decoder.head_dim = codec_int("decoder.head_dim");
    decoder.rope_theta = codec_f32("decoder.rope_theta");
    decoder.rms_norm_eps = codec_f32("decoder.rms_norm_eps");
    decoder.upsample_rates = codec_ints("decoder.upsample_rates");
    decoder.upsampling_ratios = codec_ints("decoder.upsampling_ratios");
    auto & tokenizer = config.speech_tokenizer;
    tokenizer.model_type = config.tokenizer_type;
    tokenizer.input_sample_rate = static_cast<int>(codec_int("input_sample_rate"));
    tokenizer.output_sample_rate = static_cast<int>(codec_int("output_sample_rate"));
    tokenizer.num_quantizers = decoder.num_quantizers;
    tokenizer.codebook_size = decoder.codebook_size;

    out->model_weights = assets::qwentts_cpp::open_renamed(path, talker_file_rules());
    out->speech_tokenizer_weights = assets::qwentts_cpp::open_renamed(codec_path, codec_file_rules());
    validate_config(out->config);
    return out;
}

}  // namespace

bool is_qwentts_cpp_file(const std::filesystem::path & path) {
    return assets::qwentts_cpp::is_file(path, assets::qwentts_cpp::kTalkerArchitecture);
}

std::shared_ptr<const Qwen3TTSAssets> apply_qwen3_tts_lora(
    std::shared_ptr<const Qwen3TTSAssets> assets,
    const std::unordered_map<std::string, std::string> & options) {
    const auto path = runtime::find_option(options, {"qwen3_tts.lora"});
    if (!path || path->empty()) {
        return assets;
    }
    engine::assets::WeightAdapterReadOptions read_options;
    read_options.require_scaling_metadata = true;
    read_options.strength = runtime::parse_finite_float_option(options, {"qwen3_tts.lora_scale"}).value_or(1.0F);
    // A qwentts.cpp adapter has no alpha or config: lora_scale multiplies B*A, as qwentts.cpp applies it.
    if (assets->qwentts_cpp) {
        read_options.scale_override = 1.0F;
    }
    const auto adapter_path = std::filesystem::u8path(*path);
    auto adapter = engine::assets::read_weight_adapter(adapter_path, read_options);
    engine::assets::WeightAdapterBindings bindings;
    for (const auto & tensor : assets->model_weights->tensors()) {
        bindings.add(tensor.name, tensor.name);
        if (tensor.name.rfind("talker.", 0) == 0) {
            bindings.add(tensor.name.substr(7), tensor.name);
            if (assets->qwentts_cpp && tensor.name.rfind("talker.model.layers.", 0) == 0) {
                bindings.add(tensor.name.substr(13), tensor.name);
            }
        }
    }
    auto plan = engine::assets::bind_weight_adapter(
        *assets->model_weights, std::move(adapter), bindings, engine::assets::WeightMergeMode::DeltaF32);
    auto adapted = std::make_shared<Qwen3TTSAssets>(*assets);
    const auto directory = io::is_existing_directory(adapter_path) ? adapter_path : adapter_path.parent_path();
    const auto speaker_file = engine::assets::find_tensor_file(directory, "speaker_embedding");
    if (speaker_file) {
        const auto config = json::parse_file(directory / "tts_config.json");
        if (json::require_string(config, "tts_model_type") != "custom_voice") {
            throw std::runtime_error("Qwen3 TTS adapter speaker embedding requires a custom_voice tts_config.json");
        }
        const auto talker = parse_talker_config(config.require("talker_config"));
        if (talker.hidden_size != assets->config.talker.hidden_size ||
            talker.vocab_size != assets->config.talker.vocab_size || talker.speaker_id.size() != 1) {
            throw std::runtime_error("Qwen3 TTS adapter speaker embedding requires one speaker and matching base dimensions");
        }
        const auto id = talker.speaker_id.begin()->second;
        if (id < 0 || id >= talker.vocab_size) {
            throw std::runtime_error("Qwen3 TTS adapter speaker ID is outside the codec embedding vocabulary");
        }
        const auto speaker_source = engine::assets::open_tensor_source(*speaker_file);
        const auto speaker = speaker_source->require_f32("speaker_embedding", {talker.hidden_size});
        const std::string name = "talker.model.codec_embedding.weight";
        if (plan.updates.count(name) || plan.replacements.count(name)) {
            throw std::runtime_error("Qwen3 TTS adapter supplies both codec embedding updates and a speaker sidecar");
        }
        auto embedding = assets->model_weights->require_f32(name, {talker.vocab_size, talker.hidden_size});
        std::copy(speaker.begin(), speaker.end(), embedding.begin() + id * talker.hidden_size);
        plan.replacements.emplace(name, engine::assets::WeightReplacement{
            {talker.vocab_size, talker.hidden_size}, std::move(embedding)});
        adapted->config.variant = Qwen3TTSVariant::CustomVoice;
        adapted->config.tts_model_type = "custom_voice";
        adapted->config.talker.speaker_id = talker.speaker_id;
        adapted->config.talker.speaker_dialect = talker.speaker_dialect;
    }
    adapted->model_weights = engine::assets::make_weight_adapter_source(
        assets->model_weights, std::move(plan), "qwen3_tts.lora");
    return adapted;
}

std::shared_ptr<const Qwen3TTSAssets> load_qwen3_tts_assets(const std::filesystem::path & model_path) {
    if (is_qwentts_cpp_file(model_path)) {
        return load_qwentts_cpp_assets(model_path);
    }
    auto resources = engine::model_spec::load_resource_bundle(
        model_path,
        engine::model_spec::default_spec_path("qwen3_tts"));
    auto assets = std::make_shared<Qwen3TTSAssets>();
    assets->config = parse_config(resources);
    validate_config(assets->config);
    assets->model_weights = resources.open_tensor_source("model_weights");
    assets->speech_tokenizer_weights = resources.open_tensor_source("speech_tokenizer_weights");
    assets->speech_decoder_config = codecs::parse_qwen3_audio_tokenizer_decoder_config(
        resources.parse_json("speech_tokenizer_config"));
    assets->resources = std::move(resources);
    return assets;
}

}  // namespace engine::models::qwen3_tts
