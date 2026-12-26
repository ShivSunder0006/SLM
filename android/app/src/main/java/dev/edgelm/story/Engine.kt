package dev.edgelm.story

import kotlinx.coroutines.flow.Flow

/** What the ViewModels need from the model; [LlamaEngine] on device, fakes in unit tests. */
interface Engine {
    suspend fun ensureLoaded(onProgress: (Float) -> Unit = {}): Result<Unit>
    fun generate(prompt: String, p: GenerationParams): Flow<GenEvent>

    /** Phase 8b score of word a vs word b after [context]; NaN if it cannot be scored. */
    suspend fun score(context: String, a: String, b: String): Double
    fun stop()
    fun close()
}
