#include <jni.h>
#include <android/log.h>
#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#define LOG_TAG "KBoardLlm"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

static bool g_backend_initialized = false;

static void kboard_llama_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_print(ANDROID_LOG_WARN, LOG_TAG, "%s", text);
    }
}

static std::string to_ascii_lower(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

static bool is_valid_word_piece(const std::string & s) {
    if (s.size() < 2 || s[0] != ' ') return false;
    bool has_alpha = false;
    for (size_t i = 1; i < s.size(); ++i) {
        unsigned char ch = static_cast<unsigned char>(s[i]);
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
            has_alpha = true;
        } else if (ch == '\'') {
            // allow contractions like 's, don't
        } else {
            return false;
        }
    }
    return has_alpha;
}

struct LlmEngine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext * batch = nullptr;
    int32_t vocab_size = 0;
    int32_t n_ctx = 512;
    bool has_logits = false;
    int32_t last_total_tokens = 0;
    int32_t last_reused_tokens = 0;
    int32_t last_eval_tokens = 0;

    std::vector<llama_token> cached_tokens;
    std::vector<float> log_probs;

    struct WordScoreSpec {
        llama_token first_tok = LLAMA_TOKEN_NULL;
        float multi_token_penalty = 0.0f;
    };

    // Pre-decoded vocabulary metadata built once at load time for microsecond lookups
    std::vector<std::string> word_start_words; // trimmed word for valid leading-space word tokens
    std::vector<llama_token> word_start_ids;
    std::unordered_map<std::string, llama_token> exact_word_to_token;
    std::unordered_map<std::string, llama_token> lower_word_to_token;
    std::unordered_map<std::string, WordScoreSpec> word_score_cache;

    ~LlmEngine() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    void build_vocab_index() {
        word_start_words.reserve(vocab_size / 3);
        word_start_ids.reserve(vocab_size / 3);
        exact_word_to_token.reserve(vocab_size / 2);
        lower_word_to_token.reserve(vocab_size / 2);

        char buf[128];
        for (llama_token id = 0; id < vocab_size; ++id) {
            int32_t n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
            if (n <= 1 || n >= static_cast<int32_t>(sizeof(buf))) continue;
            std::string piece(buf, static_cast<size_t>(n));
            if (!is_valid_word_piece(piece)) continue;

            std::string word = piece.substr(1);
            word_start_words.push_back(word);
            word_start_ids.push_back(id);

            exact_word_to_token.emplace(word, id);
            std::string low = to_ascii_lower(word);
            // Prefer lowercase token if both "Word" and "word" exist
            auto it = lower_word_to_token.find(low);
            if (it == lower_word_to_token.end() || word == low) {
                lower_word_to_token[low] = id;
            }
        }
        LOGI("Indexed %zu leading-space word tokens out of %d vocab", word_start_ids.size(), vocab_size);
    }

    WordScoreSpec resolve_word_spec(const std::string & word) {
        auto it_cached = word_score_cache.find(word);
        if (it_cached != word_score_cache.end()) return it_cached->second;

        // 1. Exact-case single leading-space token (best match for proper nouns, "I", common words)
        auto it_exact = exact_word_to_token.find(word);
        if (it_exact != exact_word_to_token.end()) {
            WordScoreSpec spec{it_exact->second, 0.0f};
            word_score_cache.emplace(word, spec);
            return spec;
        }

        // 2. Lowercase single leading-space token
        std::string low = to_ascii_lower(word);
        auto it_low = lower_word_to_token.find(low);
        if (it_low != lower_word_to_token.end()) {
            WordScoreSpec spec{it_low->second, 0.0f};
            word_score_cache.emplace(word, spec);
            return spec;
        }

        // 3. Multi-token BPE word / contraction: tokenize " " + word and apply calibrated continuation prior
        std::string spaced = " " + word;
        llama_token tmp[8];
        int32_t n = llama_tokenize(vocab, spaced.c_str(), static_cast<int32_t>(spaced.size()), tmp, 8, false, false);
        if (n <= 0) {
            WordScoreSpec none{LLAMA_TOKEN_NULL, 0.0f};
            word_score_cache.emplace(word, none);
            return none;
        }
        if (n == 1) {
            WordScoreSpec spec{tmp[0], 0.0f};
            word_score_cache.emplace(word, spec);
            return spec;
        }

        char p0_buf[128];
        char p1_buf[128];
        int32_t p0_len = llama_token_to_piece(vocab, tmp[0], p0_buf, sizeof(p0_buf), 0, false);
        int32_t p1_len = llama_token_to_piece(vocab, tmp[1], p1_buf, sizeof(p1_buf), 0, false);
        std::string p0 = (p0_len > 0 && p0_len < static_cast<int32_t>(sizeof(p0_buf)))
            ? std::string(p0_buf, static_cast<size_t>(p0_len))
            : "";
        std::string p1 = (p1_len > 0 && p1_len < static_cast<int32_t>(sizeof(p1_buf)))
            ? std::string(p1_buf, static_cast<size_t>(p1_len))
            : "";

        std::string lead = (!p0.empty() && p0[0] == ' ') ? p0.substr(1) : p0;
        std::string lead_low = to_ascii_lower(lead);
        float coverage = word.empty()
            ? 0.0f
            : std::min(1.0f, static_cast<float>(lead.size()) / static_cast<float>(word.size()));

        bool is_contraction = (n == 2 && !p1.empty() && p1[0] == '\'');
        float penalty = 0.0f;
        if (is_contraction) {
            // Contraction stems like "didn"+"'t", "shouldn"+"'t" have ~0.99 continuation probability,
            // while standalone pronouns/modals ("we"+"'ll", "can"+"'t") need a moderate discount so
            // they don't tie with or hijack the bare pronoun when bare "we" is intended.
            bool is_negation_stem = (lead_low.size() >= 3 && lead_low.back() == 'n' &&
                (lead_low == "didn" || lead_low == "don" || lead_low == "doesn" ||
                 lead_low == "isn" || lead_low == "aren" || lead_low == "wasn" ||
                 lead_low == "weren" || lead_low == "hasn" || lead_low == "haven" ||
                 lead_low == "hadn" || lead_low == "wouldn" || lead_low == "couldn" ||
                 lead_low == "shouldn" || lead_low == "won" || lead_low == "ain"));
            penalty = is_negation_stem ? -0.25f : -1.05f;
        } else {
            // Guard against short common prefixes ("in", "a", "to", "re") falsely boosting unrelated
            // multi-token words ("inanimate", "aardvark") with the short word's sky-high log-prob.
            bool is_short_standalone = (lead_low.size() <= 3 && lower_word_to_token.count(lead_low) > 0);
            if (is_short_standalone) {
                penalty = -2.20f * (1.0f - coverage) - 0.90f * static_cast<float>(n - 1);
            } else {
                penalty = -1.10f * (1.0f - coverage) - 0.55f * static_cast<float>(n - 1);
            }
        }

        WordScoreSpec spec{tmp[0], penalty};
        word_score_cache.emplace(word, spec);
        return spec;
    }

    float eval_context(const std::string & prompt) {
        auto t0 = std::chrono::steady_clock::now();

        int32_t max_toks = n_ctx - 8;
        std::vector<llama_token> tokens(static_cast<size_t>(max_toks));
        int32_t n_toks = llama_tokenize(
            vocab,
            prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            tokens.data(),
            max_toks,
            true,
            false
        );
        if (n_toks < 0) {
            // Prompt too long -> tokenize full and keep the tail
            int32_t needed = -n_toks;
            std::vector<llama_token> all_tokens(static_cast<size_t>(needed));
            n_toks = llama_tokenize(
                vocab,
                prompt.c_str(),
                static_cast<int32_t>(prompt.size()),
                all_tokens.data(),
                needed,
                true,
                false
            );
            if (n_toks <= 0) return -1.0f;
            int32_t keep = std::min(n_toks, max_toks);
            tokens.assign(all_tokens.end() - keep, all_tokens.end());
            n_toks = keep;
        } else {
            tokens.resize(static_cast<size_t>(n_toks));
        }

        if (n_toks == 0) {
            has_logits = false;
            return 0.0f;
        }

        // Longest common prefix with existing KV cache
        size_t common = 0;
        const size_t min_len = std::min(cached_tokens.size(), tokens.size());
        while (common < min_len && cached_tokens[common] == tokens[common]) {
            common++;
        }

        // Exact cache hit!
        if (common == tokens.size() && cached_tokens.size() == tokens.size() && has_logits) {
            last_total_tokens = static_cast<int32_t>(tokens.size());
            last_reused_tokens = static_cast<int32_t>(tokens.size());
            last_eval_tokens = 0;
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<float, std::milli>(t1 - t0).count();
        }

        // If prompt shrank to a strict prefix of cached_tokens, re-evaluate the last token to get its logits
        if (common == tokens.size() && common > 0) {
            common = tokens.size() - 1;
        }

        llama_memory_t mem = llama_get_memory(ctx);
        if (common < cached_tokens.size()) {
            if (common == 0) {
                llama_memory_clear(mem, false);
            } else {
                if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common), -1)) {
                    // Fallback: full reset if partial removal isn't supported by model memory type
                    llama_memory_clear(mem, false);
                    common = 0;
                }
            }
        }

        // Decode new suffix tokens in chunks of n_batch
        const int32_t chunk_size = 128;
        size_t pos = common;
        while (pos < tokens.size()) {
            size_t end = std::min(pos + static_cast<size_t>(chunk_size), tokens.size());
            llama_batch_ext_clear(batch);
            for (size_t i = pos; i < end; ++i) {
                int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
                if (idx < 0) return -2.0f;
                llama_pos p = static_cast<llama_pos>(i);
                llama_batch_ext_set_pos(batch, idx, &p);
                bool want_logits = (i + 1 == tokens.size());
                llama_batch_ext_set_output_logits(batch, idx, want_logits);
            }
            int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                LOGE("llama_process failed rc=%d (pos=%zu end=%zu)", rc, pos, end);
                llama_memory_clear(mem, false);
                cached_tokens.clear();
                has_logits = false;
                return -3.0f;
            }
            pos = end;
        }

        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            has_logits = false;
            return -4.0f;
        }

        // Log-softmax into log_probs
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < vocab_size; ++i) {
            if (logits[i] > max_logit) max_logit = logits[i];
        }
        double sum_exp = 0.0;
        for (int32_t i = 0; i < vocab_size; ++i) {
            sum_exp += std::exp(static_cast<double>(logits[i] - max_logit));
        }
        float log_z = max_logit + static_cast<float>(std::log(sum_exp));
        for (int32_t i = 0; i < vocab_size; ++i) {
            log_probs[static_cast<size_t>(i)] = logits[i] - log_z;
        }

        last_total_tokens = static_cast<int32_t>(tokens.size());
        last_reused_tokens = static_cast<int32_t>(common);
        last_eval_tokens = static_cast<int32_t>(tokens.size() - common);
        cached_tokens = std::move(tokens);
        has_logits = true;

        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<float, std::milli>(t1 - t0).count();
    }
};

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeIsAvailable(JNIEnv *, jclass) {
    return JNI_TRUE;
}

JNIEXPORT jlong JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeLoadModel(
    JNIEnv * env,
    jclass,
    jstring jpath,
    jint n_ctx,
    jint n_threads
) {
    if (!g_backend_initialized) {
        llama_log_set(kboard_llama_log_cb, nullptr);
        llama_backend_init();
        g_backend_initialized = true;
    }

    const char * path_c = env->GetStringUTFChars(jpath, nullptr);
    if (!path_c) return 0;
    std::string path(path_c);
    env->ReleaseStringUTFChars(jpath, path_c);

    auto t0 = std::chrono::steady_clock::now();
    llama_model_params mparams = llama_model_default_params();

    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) {
        LOGE("Failed to load GGUF model from %s", path.c_str());
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(std::max(128, static_cast<int>(n_ctx)));
    cparams.n_batch = 128;
    cparams.n_ubatch = 128;
    cparams.n_threads = std::max(1, static_cast<int>(n_threads));
    cparams.n_threads_batch = std::max(1, static_cast<int>(n_threads));
    cparams.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        LOGE("Failed to init llama_context for %s", path.c_str());
        llama_model_free(model);
        return 0;
    }

    auto * engine = new LlmEngine();
    engine->model = model;
    engine->ctx = ctx;
    engine->vocab = llama_model_get_vocab(model);
    engine->vocab_size = llama_vocab_n_tokens(engine->vocab);
    engine->n_ctx = static_cast<int32_t>(cparams.n_ctx);
    engine->batch = llama_batch_ext_init(ctx);
    engine->log_probs.resize(static_cast<size_t>(engine->vocab_size), -20.0f);
    engine->build_vocab_index();

    auto t1 = std::chrono::steady_clock::now();
    float load_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    LOGI("Loaded GGUF %s in %.1f ms (vocab=%d, n_ctx=%d, threads=%d)",
         path.c_str(), load_ms, engine->vocab_size, engine->n_ctx, cparams.n_threads);

    return reinterpret_cast<jlong>(engine);
}

JNIEXPORT void JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeUnloadModel(
    JNIEnv *,
    jclass,
    jlong handle
) {
    if (handle == 0) return;
    auto * engine = reinterpret_cast<LlmEngine *>(handle);
    delete engine;
    LOGI("Unloaded GGUF model");
}

JNIEXPORT jfloat JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeEvalContext(
    JNIEnv * env,
    jclass,
    jlong handle,
    jstring jprompt
) {
    if (handle == 0 || !jprompt) return -1.0f;
    auto * engine = reinterpret_cast<LlmEngine *>(handle);
    const char * prompt_c = env->GetStringUTFChars(jprompt, nullptr);
    if (!prompt_c) return -1.0f;
    std::string prompt(prompt_c);
    env->ReleaseStringUTFChars(jprompt, prompt_c);

    return engine->eval_context(prompt);
}

JNIEXPORT jobjectArray JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeGetTopNextWords(
    JNIEnv * env,
    jclass,
    jlong handle,
    jint max_count
) {
    jclass str_cls = env->FindClass("java/lang/String");
    if (handle == 0 || max_count <= 0) {
        return env->NewObjectArray(0, str_cls, nullptr);
    }
    auto * engine = reinterpret_cast<LlmEngine *>(handle);
    if (!engine->has_logits) {
        return env->NewObjectArray(0, str_cls, nullptr);
    }

    const size_t k = static_cast<size_t>(std::min(static_cast<int>(max_count), 64));
    struct Candidate {
        float lp;
        size_t idx;
    };
    std::vector<Candidate> top;
    top.reserve(k + 1);

    for (size_t i = 0; i < engine->word_start_ids.size(); ++i) {
        llama_token tid = engine->word_start_ids[i];
        float lp = engine->log_probs[static_cast<size_t>(tid)];
        if (top.size() < k || lp > top.back().lp) {
            size_t pos = top.size();
            top.push_back({lp, i});
            while (pos > 0 && top[pos].lp > top[pos - 1].lp) {
                std::swap(top[pos], top[pos - 1]);
                --pos;
            }
            if (top.size() > k) top.pop_back();
        }
    }

    jobjectArray out = env->NewObjectArray(static_cast<jsize>(top.size()), str_cls, nullptr);
    char score_buf[32];
    for (size_t i = 0; i < top.size(); ++i) {
        snprintf(score_buf, sizeof(score_buf), "%.4f", top[i].lp);
        std::string entry = engine->word_start_words[top[i].idx] + "\t" + score_buf;
        jstring jstr = env->NewStringUTF(entry.c_str());
        env->SetObjectArrayElement(out, static_cast<jsize>(i), jstr);
        env->DeleteLocalRef(jstr);
    }
    return out;
}

JNIEXPORT jfloatArray JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeScoreWords(
    JNIEnv * env,
    jclass,
    jlong handle,
    jobjectArray jwords
) {
    if (!jwords) return env->NewFloatArray(0);
    jsize count = env->GetArrayLength(jwords);
    jfloatArray out = env->NewFloatArray(count);
    if (count == 0) return out;

    std::vector<jfloat> scores(static_cast<size_t>(count), std::numeric_limits<float>::quiet_NaN());
    if (handle != 0) {
        auto * engine = reinterpret_cast<LlmEngine *>(handle);
        if (engine->has_logits) {
            for (jsize i = 0; i < count; ++i) {
                auto jw = static_cast<jstring>(env->GetObjectArrayElement(jwords, i));
                if (!jw) continue;
                const char * wc = env->GetStringUTFChars(jw, nullptr);
                if (wc) {
                    LlmEngine::WordScoreSpec spec = engine->resolve_word_spec(wc);
                    if (spec.first_tok >= 0 && spec.first_tok < engine->vocab_size) {
                        scores[static_cast<size_t>(i)] =
                            engine->log_probs[static_cast<size_t>(spec.first_tok)] + spec.multi_token_penalty;
                    }
                    env->ReleaseStringUTFChars(jw, wc);
                }
                env->DeleteLocalRef(jw);
            }
        }
    }
    env->SetFloatArrayRegion(out, 0, count, scores.data());
    return out;
}

JNIEXPORT jintArray JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeGetLastEvalStats(
    JNIEnv * env,
    jclass,
    jlong handle
) {
    jint stats[3] = {0, 0, 0};
    if (handle != 0) {
        auto * engine = reinterpret_cast<LlmEngine *>(handle);
        stats[0] = engine->last_total_tokens;
        stats[1] = engine->last_reused_tokens;
        stats[2] = engine->last_eval_tokens;
    }
    jintArray out = env->NewIntArray(3);
    env->SetIntArrayRegion(out, 0, 3, stats);
    return out;
}

} // extern "C"
