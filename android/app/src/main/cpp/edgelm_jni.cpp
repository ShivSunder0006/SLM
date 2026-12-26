// EdgeLM JNI bridge (Phase 10, ADR-026): story continuation and Tug of Words scoring on llama.cpp.
//
// llama.h at the pinned tag (b13683). All calls for one handle come from a single Kotlin thread
// (LlamaEngine's dispatcher); only requestStop may come from another thread (atomic flag).
// Text goes to Java as UTF-16 (NewString) built from complete UTF-8 code points: NewStringUTF
// takes *modified* UTF-8, which cannot carry 4-byte characters such as emoji.
#include <android/log.h>
#include <jni.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

#define TAG "edgelm"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_ctx = 512;
    std::atomic<bool> stop{false};
    int n_prompt = 0, n_gen = 0;
    double prompt_ms = 0, gen_ms = 0;
};

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string jstr(JNIEnv * env, jstring s) {
    if (!s) return {};
    // GetStringUTFChars returns modified UTF-8; convert from UTF-16 ourselves to get real UTF-8.
    const jsize n = env->GetStringLength(s);
    const jchar * c = env->GetStringChars(s, nullptr);
    std::string out;
    for (jsize i = 0; i < n; ++i) {
        uint32_t cp = c[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n && c[i + 1] >= 0xDC00 && c[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (c[i + 1] - 0xDC00);
            ++i;
        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
            cp = 0xFFFD;  // lone surrogate
        }
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F));
        }
    }
    env->ReleaseStringChars(s, c);
    return out;
}

// Length of the longest prefix of buf made of complete UTF-8 sequences. Invalid lead bytes count
// as complete (they become U+FFFD) so a bad byte can never stall the stream.
size_t complete_prefix(const std::string & buf) {
    size_t i = 0;
    while (i < buf.size()) {
        const unsigned char b = buf[i];
        size_t len = b < 0x80 ? 1 : (b >> 5) == 0x6 ? 2 : (b >> 4) == 0xE ? 3 : (b >> 3) == 0x1E ? 4 : 1;
        if (i + len > buf.size()) break;
        i += len;
    }
    return i;
}

jstring to_jstring(JNIEnv * env, const std::string & s) {
    std::vector<jchar> u;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = s[i];
        uint32_t cp;
        size_t len;
        if (b < 0x80) { cp = b; len = 1; }
        else if ((b >> 5) == 0x6) { cp = b & 0x1F; len = 2; }
        else if ((b >> 4) == 0xE) { cp = b & 0x0F; len = 3; }
        else if ((b >> 3) == 0x1E) { cp = b & 0x07; len = 4; }
        else { cp = 0xFFFD; len = 1; }
        bool ok = i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) {
            const unsigned char c = s[i + k];
            if ((c >> 6) != 0x2) ok = false; else cp = (cp << 6) | (c & 0x3F);
        }
        if (!ok) { cp = 0xFFFD; len = 1; }
        if (cp >= 0x10000) {
            cp -= 0x10000;
            u.push_back(jchar(0xD800 + (cp >> 10)));
            u.push_back(jchar(0xDC00 + (cp & 0x3FF)));
        } else {
            u.push_back(jchar(cp));
        }
        i += len;
    }
    return env->NewString(u.data(), jsize(u.size()));
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special) {
    int n = -llama_tokenize(vocab, text.c_str(), int32_t(text.size()), nullptr, 0, add_special, false);
    std::vector<llama_token> t(std::max(n, 0));
    if (n > 0) {
        llama_tokenize(vocab, text.c_str(), int32_t(text.size()), t.data(), n, add_special, false);
    }
    return t;
}

std::string piece(const llama_vocab * vocab, llama_token id) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, id, buf, sizeof buf, 0, false);
    return n > 0 ? std::string(buf, n) : std::string();
}

// Decode tokens into an empty KV cache, logits only at the last position. 0 on success.
int decode_prompt(Engine * e, const std::vector<llama_token> & toks) {
    llama_memory_clear(llama_get_memory(e->ctx), true);
    llama_batch b = llama_batch_init(int32_t(toks.size()), 0, 1);
    b.n_tokens = int32_t(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i];
        b.pos[i] = int32_t(i);
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = i + 1 == toks.size();
    }
    const int rc = llama_decode(e->ctx, b);
    llama_batch_free(b);
    return rc;
}

}  // namespace

extern "C" {

JNIEXPORT void JNICALL Java_dev_edgelm_story_EdgeLmNative_init(JNIEnv * env, jobject, jstring libDir) {
    static bool done = false;
    if (done) return;
    ggml_backend_load_all_from_path(jstr(env, libDir).c_str());
    llama_backend_init();
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        LOGI("backend: %s", ggml_backend_reg_name(ggml_backend_reg_get(i)));
    }
    done = true;
}

JNIEXPORT jlong JNICALL Java_dev_edgelm_story_EdgeLmNative_loadModel(
        JNIEnv * env, jobject, jstring path, jint nCtx, jint nThreads) {
    auto * e = new Engine();
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.n_gpu_layers = 0;
    e->model = llama_model_load_from_file(jstr(env, path).c_str(), mp);
    if (!e->model) { LOGE("model load failed"); delete e; return 0; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = uint32_t(nCtx);
    cp.n_batch = uint32_t(nCtx);
    cp.n_ubatch = uint32_t(nCtx);
    cp.n_seq_max = 1;
    cp.n_threads = nThreads;
    cp.n_threads_batch = nThreads;
    e->ctx = llama_init_from_model(e->model, cp);
    if (!e->ctx) { LOGE("context init failed"); llama_model_free(e->model); delete e; return 0; }
    e->vocab = llama_model_get_vocab(e->model);
    e->n_ctx = nCtx;
    LOGI("model loaded: n_ctx %d, threads %d", nCtx, nThreads);
    return reinterpret_cast<jlong>(e);
}

JNIEXPORT jint JNICALL Java_dev_edgelm_story_EdgeLmNative_generate(
        JNIEnv * env, jobject, jlong handle, jstring jprompt, jint maxTokens, jfloat temperature,
        jint topK, jfloat topP, jint seed, jboolean greedy, jboolean ignoreEos, jobject cb) {
    auto * e = reinterpret_cast<Engine *>(handle);
    if (!e) return -1;
    e->stop = false;
    e->n_prompt = e->n_gen = 0;
    e->prompt_ms = e->gen_ms = 0;
    jclass cls = env->GetObjectClass(cb);
    jmethodID onToken = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)Z");
    if (!onToken) { env->ExceptionClear(); return -2; }

    const auto toks = tokenize(e->vocab, jstr(env, jprompt), true);  // BOS added
    if (toks.empty() || int(toks.size()) >= e->n_ctx - 1) return -3;
    e->n_prompt = int(toks.size());
    auto t0 = Clock::now();
    if (decode_prompt(e, toks) != 0) return -4;
    e->prompt_ms = ms_since(t0);

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (greedy) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(topK));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(topP, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(uint32_t(seed)));
    }
    std::string pending;
    int pos = int(toks.size());
    bool keep = true;
    llama_batch one = llama_batch_init(1, 0, 1);
    t0 = Clock::now();
    while (keep && e->n_gen < maxTokens && pos < e->n_ctx && !e->stop.load()) {
        const llama_token id = llama_sampler_sample(smpl, e->ctx, -1);
        // ignoreEos: profiling only (roadmap step 9: a fixed 256 new tokens per run)
        if (!ignoreEos && llama_vocab_is_eog(e->vocab, id)) break;
        ++e->n_gen;
        pending += piece(e->vocab, id);
        const size_t n = complete_prefix(pending);
        if (n > 0) {
            jstring js = to_jstring(env, pending.substr(0, n));
            pending.erase(0, n);
            keep = env->CallBooleanMethod(cb, onToken, js);
            env->DeleteLocalRef(js);
            if (env->ExceptionCheck()) { env->ExceptionClear(); keep = false; }
        }
        if (!keep || e->stop.load()) break;
        one.n_tokens = 1;
        one.token[0] = id;
        one.pos[0] = pos++;
        one.n_seq_id[0] = 1;
        one.seq_id[0][0] = 0;
        one.logits[0] = 1;
        if (llama_decode(e->ctx, one) != 0) break;
    }
    e->gen_ms = ms_since(t0);
    if (!pending.empty()) {  // incomplete trailing bytes become U+FFFD
        jstring js = to_jstring(env, pending);
        env->CallBooleanMethod(cb, onToken, js);
        env->DeleteLocalRef(js);
        if (env->ExceptionCheck()) env->ExceptionClear();
    }
    llama_batch_free(one);
    llama_sampler_free(smpl);
    return e->n_gen;
}

JNIEXPORT void JNICALL Java_dev_edgelm_story_EdgeLmNative_requestStop(JNIEnv *, jobject, jlong handle) {
    auto * e = reinterpret_cast<Engine *>(handle);
    if (e) e->stop = true;
}

JNIEXPORT jstring JNICALL Java_dev_edgelm_story_EdgeLmNative_lastStatsJson(JNIEnv * env, jobject, jlong handle) {
    auto * e = reinterpret_cast<Engine *>(handle);
    char buf[160];
    snprintf(buf, sizeof buf, "{\"n_prompt\":%d,\"prompt_ms\":%.3f,\"n_gen\":%d,\"gen_ms\":%.3f}",
             e ? e->n_prompt : 0, e ? e->prompt_ms : 0.0, e ? e->n_gen : 0, e ? e->gen_ms : 0.0);
    return env->NewStringUTF(buf);  // ASCII only
}

// log P(" "+wordA) - log P(" "+wordB) after context (BOS added), at the last position: the
// Phase 8b score. NaN on error (a word that is not one token, or a context that does not fit).
JNIEXPORT jdouble JNICALL Java_dev_edgelm_story_EdgeLmNative_scorePair(
        JNIEnv * env, jobject, jlong handle, jstring context, jstring wordA, jstring wordB) {
    auto * e = reinterpret_cast<Engine *>(handle);
    if (!e) return NAN;
    const auto ta = tokenize(e->vocab, " " + jstr(env, wordA), false);
    const auto tb = tokenize(e->vocab, " " + jstr(env, wordB), false);
    if (ta.size() != 1 || tb.size() != 1) return NAN;
    const auto toks = tokenize(e->vocab, jstr(env, context), true);
    if (toks.empty() || int(toks.size()) > e->n_ctx) return NAN;
    auto t0 = Clock::now();
    if (decode_prompt(e, toks) != 0) return NAN;
    const float * lg = llama_get_logits_ith(e->ctx, int32_t(toks.size()) - 1);
    e->n_prompt = int(toks.size());
    e->prompt_ms = ms_since(t0);
    e->n_gen = 0;
    e->gen_ms = 0;
    return double(lg[ta[0]]) - double(lg[tb[0]]);  // log-softmax differences equal logit differences
}

JNIEXPORT jint JNICALL Java_dev_edgelm_story_EdgeLmNative_tokenCount(
        JNIEnv * env, jobject, jlong handle, jstring text, jboolean addSpecial) {
    auto * e = reinterpret_cast<Engine *>(handle);
    return e ? jint(tokenize(e->vocab, jstr(env, text), addSpecial).size()) : -1;
}

JNIEXPORT void JNICALL Java_dev_edgelm_story_EdgeLmNative_freeModel(JNIEnv *, jobject, jlong handle) {
    auto * e = reinterpret_cast<Engine *>(handle);
    if (!e) return;
    if (e->ctx) llama_free(e->ctx);
    if (e->model) llama_model_free(e->model);
    delete e;
}

}  // extern "C"
