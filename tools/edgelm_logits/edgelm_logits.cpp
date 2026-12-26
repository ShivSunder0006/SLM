// Phase 9 logit dump (ADR-024): all-position logits from the pinned libllama for exact token ids.
//
// llama-debug --save-logits keeps only the last position of a text prompt, so P9-AC4 uses this
// small driver instead. It links the same libllama.so as the other tools (no kernels of its own).
//
//   edgelm_logits <model.gguf> <tokens.bin> <n_seqs> <seq_len> <out.bin> [n_threads]
//
// tokens.bin: int32 [n_seqs, seq_len] (BOS included by the caller); out.bin: float32
// [n_seqs, seq_len, n_vocab]. Each sequence starts from an empty KV cache.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s model.gguf tokens.bin n_seqs seq_len out.bin [n_threads]\n", argv[0]);
        return 2;
    }
    const int n_seqs = atoi(argv[3]);
    const int seq_len = atoi(argv[4]);
    const int n_threads = argc > 6 ? atoi(argv[6]) : 4;

    std::vector<int32_t> toks((size_t) n_seqs * seq_len);
    FILE * f = fopen(argv[2], "rb");
    if (!f || fread(toks.data(), sizeof(int32_t), toks.size(), f) != toks.size()) {
        fprintf(stderr, "cannot read %zu tokens from %s\n", toks.size(), argv[2]);
        return 1;
    }
    fclose(f);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = seq_len;
    cp.n_batch = seq_len;
    cp.n_ubatch = seq_len;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    FILE * out = fopen(argv[5], "wb");
    if (!out) { fprintf(stderr, "cannot open %s\n", argv[5]); return 1; }
    llama_batch batch = llama_batch_init(seq_len, 0, 1);
    for (int s = 0; s < n_seqs; ++s) {
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = seq_len;
        for (int i = 0; i < seq_len; ++i) {
            batch.token[i] = toks[(size_t) s * seq_len + i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at seq %d\n", s); return 1; }
        for (int i = 0; i < seq_len; ++i) {
            const float * lg = llama_get_logits_ith(ctx, i);
            fwrite(lg, sizeof(float), n_vocab, out);
        }
    }
    fclose(out);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    printf("n_vocab %d, wrote %d x %d positions\n", n_vocab, n_seqs, seq_len);
    return 0;
}
