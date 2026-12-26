package dev.edgelm.story

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** Scripted engine for JVM tests: tokens to stream, and a score per context. */
class FakeEngine(
    private val tokens: List<String> = listOf("Once", " upon", " a", " time"),
    private val scores: (String) -> Double = { 0.0 },
    private val loadError: String? = null,
    private val installSteps: List<Float> = emptyList(),
    private val onInstall: (Float) -> Unit = {},
) : Engine {
    @Volatile var stopped = false
    val scoredContexts = mutableListOf<String>()

    override suspend fun ensureLoaded(onProgress: (Float) -> Unit): Result<Unit> {
        installSteps.forEach { onProgress(it); onInstall(it) }
        return if (loadError == null) Result.success(Unit) else Result.failure(IllegalStateException(loadError))
    }

    override fun generate(prompt: String, p: GenerationParams): Flow<GenEvent> = flow {
        stopped = false
        var n = 0
        for (t in tokens) {
            if (stopped || n >= p.maxTokens) break
            emit(GenEvent.Token(t))
            n++
        }
        emit(GenEvent.Done(GenStats(3, 1.0, n, 2.0)))
    }

    override suspend fun score(context: String, a: String, b: String): Double {
        scoredContexts += context
        return scores(context)
    }

    override fun stop() { stopped = true }
    override fun close() = Unit
}
