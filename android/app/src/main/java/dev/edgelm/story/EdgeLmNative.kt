package dev.edgelm.story

/** Token callback from native code; return false to stop generation. */
fun interface TokenCallback {
    fun onToken(piece: String): Boolean
}

/** JNI bridge to app/src/main/cpp/edgelm_jni.cpp. Call only from [LlamaEngine]'s thread. */
object EdgeLmNative {
    init {
        System.loadLibrary("edgelm")
    }

    external fun init(nativeLibDir: String)

    /** 0 on failure. */
    external fun loadModel(path: String, nCtx: Int, nThreads: Int): Long

    /** Tokens generated, or < 0 on error. [ignoreEos] is for profiling only (fixed-length runs). */
    external fun generate(
        handle: Long, prompt: String, maxTokens: Int, temperature: Float, topK: Int, topP: Float,
        seed: Int, greedy: Boolean, ignoreEos: Boolean, cb: TokenCallback,
    ): Int

    /** Safe from any thread. */
    external fun requestStop(handle: Long)

    /** {"n_prompt","prompt_ms","n_gen","gen_ms"} of the last generate or scorePair call. */
    external fun lastStatsJson(handle: Long): String

    /** log P(" "+wordA) - log P(" "+wordB) after context (BOS added); NaN on error. */
    external fun scorePair(handle: Long, context: String, wordA: String, wordB: String): Double

    external fun tokenCount(handle: Long, text: String, addSpecial: Boolean): Int

    external fun freeModel(handle: Long)
}
