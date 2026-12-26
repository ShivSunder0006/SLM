// Phase 9 driver (ADR-024): logits or greedy tokens from the pinned libllama for exact token ids.
//
// llama-debug --save-logits keeps only the last position of a text prompt, so Phase 9 uses this
// small driver. It links the same libllama.so as the other tools and has no kernels of its own.
//
//   edgelm_logits <mode> <model.gguf> <in.bin> <out.bin> [n_threads] [max_new]
//
// in.bin (ragged int32): n, lens[n], then the n sequences' tokens back to back (BOS included by
// the caller). Each sequence starts from an empty KV cache.
//   all    -> out.bin float32: every position of every sequence, [sum(lens), n_vocab]
//   last   -> out.bin float32: the last position of each sequence, [n, n_vocab]
//   greedy -> out.bin ragged int32 like in.bin: up to max_new argmax tokens per sequence,
//             stopping after EOS (the EOS id is included)
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool read_ragged(const char * path, std::vector<std::vector<int32_t>> & seqs) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    int32_t n = 0;
    if (fread(&n, sizeof n, 1, f) != 1 || n < 0) { fclose(f); return false; }
    std::vector<int32_t> lens(n);
    if (fread(lens.data(), sizeof(int32_t), n, f) != (size_t) n) { fclose(f); return false; }
    seqs.resize(n);
    for (int i = 0; i < n; ++i) {
        seqs[i].resize(lens[i]);
        if (fread(seqs[i].data(), sizeof(int32_t), lens[i], f) != (size_t) lens[i]) { fclose(f); return false; }
    }
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s all|last|greedy model.gguf in.bin out.bin [n_threads] [max_new]\n", argv[0]);
        return 2;
    }
    const char * mode = argv[1];
    const bool all = !strcmp(mode, "all"), last = !strcmp(mode, "last"), greedy = !strcmp(mode, "greedy");
    if (!all && !last && !greedy) { fprintf(stderr, "unknown mode %s\n", mode); return 2; }
    const int n_threads = argc > 5 ? atoi(argv[5]) : 4;
    const int max_new = argc > 6 ? atoi(argv[6]) : 300;

    std::vector<std::vector<int32_t>> seqs;
    if (!read_ragged(argv[3], seqs)) { fprintf(stderr, "cannot read %s\n", argv[3]); return 1; }
    int max_len = 1;
    for (auto & s : seqs) {
        if (s.empty()) { fprintf(stderr, "empty sequence\n"); return 1; }
        if ((int) s.size() > max_len) max_len = (int) s.size();
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[2]); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const llama_token eos = llama_vocab_eos(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = greedy ? max_len + max_new : max_len;
    cp.n_batch = max_len;
    cp.n_ubatch = max_len;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    FILE * out = fopen(argv[4], "wb");
    if (!out) { fprintf(stderr, "cannot open %s\n", argv[4]); return 1; }
    std::vector<std::vector<int32_t>> gen(seqs.size());
    llama_batch batch = llama_batch_init(max_len, 0, 1);
    for (size_t s = 0; s < seqs.size(); ++s) {
        const auto & tk = seqs[s];
        const int n = (int) tk.size();
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            batch.token[i] = tk[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = all || i == n - 1;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at seq %zu\n", s); return 1; }
        if (all) {
            for (int i = 0; i < n; ++i) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, out);
        } else if (last) {
            fwrite(llama_get_logits_ith(ctx, n - 1), sizeof(float), n_vocab, out);
        } else {
            int pos = n;
            const float * lg = llama_get_logits_ith(ctx, n - 1);
            for (int k = 0; k < max_new; ++k) {
                int best = 0;
                for (int v = 1; v < n_vocab; ++v) if (lg[v] > lg[best]) best = v;  // first max on ties
                gen[s].push_back(best);
                if (best == eos || k == max_new - 1) break;
                batch.n_tokens = 1;
                batch.token[0] = best;
                batch.pos[0] = pos++;
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = 1;
                if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed in generation\n"); return 1; }
                lg = llama_get_logits_ith(ctx, 0);
            }
        }
    }
    if (greedy) {
        int32_t n = (int32_t) gen.size();
        fwrite(&n, sizeof n, 1, out);
        for (auto & g : gen) { int32_t l = (int32_t) g.size(); fwrite(&l, sizeof l, 1, out); }
        for (auto & g : gen) fwrite(g.data(), sizeof(int32_t), g.size(), out);
    }
    fclose(out);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    printf("mode %s, n_vocab %d, %zu sequences\n", mode, n_vocab, seqs.size());
    return 0;
}
