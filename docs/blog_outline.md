# Blog outline: a story model from scratch, on a phone

Working title: **I trained a small language model on free GPUs and put it on my phone. Here is what failed.**

Reader: a developer who has used language models but not trained one. Take every number from the [README](../README.md) or [model card](../MODEL_CARD.md) when writing; none are typed here.

1. **Why a 100M model on a phone**
   - Small enough to train alone and run offline; big enough to write a simple story.
   - Opening image: the game running in airplane mode.
2. **Data and tokenizer**
   - Pooling and re-splitting TinyStories, because the official validation file overlaps training.
   - The contamination check, and what partial overlap means for formulaic stories.
   - Lesson: llama.cpp identifies pre-tokenizers by hash, so the tokenizer has to be designed for the export from day one.
3. **Architecture and parameter math**
   - Matching Hugging Face Llama names and RoPE convention, so export is a rename.
   - Where the parameters go.
4. **Training on free T4s**
   - FP16 with loss scaling, since T4s have no BF16.
   - Sessions that can die: atomic checkpoints, and a resume that restores data position and random state.
   - The kill-and-resume test that made the long run boring.
5. **Ablations**
   - Fixing the decision thresholds before running.
   - Why "no detectable difference" is a useful result, and what one seed can't show.
6. **Evaluation and error analysis**
   - One look at the test set, with an access log.
   - Two perplexity methods that give different numbers for the same model.
   - What reading 60 stories showed that perplexity did not.
7. **The game that failed its test**
   - The gate, the failure, and the changes made afterwards.
   - The word-association baseline that nearly matched the transformer, and the failed word-order check.
   - Shipping it anyway, and telling players how it works.
8. **Quantization trade-offs**
   - Q4_K_M looks fine on perplexity and fails the game check.
9. **Android**
   - JNI and streaming text whose emoji are split across tokens.
   - The warm phone that made the same build look slower.
   - The keyboard bug after rotation.
10. **What I'd do next**
    - More than one seed, a cleaner scaling study, and clues the model reads in order.
