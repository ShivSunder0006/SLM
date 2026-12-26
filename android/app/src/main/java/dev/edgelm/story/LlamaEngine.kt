package dev.edgelm.story

import android.content.Context
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Owns the native model. Every native call runs on one dedicated thread ([native]), so the
 * JNIEnv is only used on the thread that made the call; [stop] is the one call allowed elsewhere.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class LlamaEngine(
    private val context: Context,
    private val nCtx: Int = 512,
    private val threads: Int = 4,
) : Engine {
    private val native: CoroutineDispatcher = Dispatchers.Default.limitedParallelism(1)
    @Volatile private var handle = 0L

    override suspend fun ensureLoaded(onProgress: (Float) -> Unit): Result<Unit> = withContext(native) {
        if (handle != 0L) return@withContext Result.success(Unit)
        runCatching {
            val model: File = ModelInstaller.install(
                context, BuildConfig.MODEL_FILE, BuildConfig.MODEL_SHA256, onProgress,
            )
            EdgeLmNative.init(context.applicationInfo.nativeLibraryDir)
            val h = EdgeLmNative.loadModel(model.absolutePath, nCtx, threads)
            check(h != 0L) { "the model failed to load" }
            handle = h
        }
    }

    override fun generate(prompt: String, p: GenerationParams): Flow<GenEvent> = callbackFlow {
        val h = handle
        if (h == 0L) {
            trySend(GenEvent.Error("model not loaded"))
            close()
            return@callbackFlow
        }
        launch(native) {
            val n = EdgeLmNative.generate(
                h, prompt, p.maxTokens, p.temperature, p.topK, p.topP, p.seed, p.greedy, false,
            ) { piece -> trySend(GenEvent.Token(piece)).isSuccess }
            if (n < 0) {
                trySend(GenEvent.Error(errorText(n)))
            } else {
                trySend(GenEvent.Done(GenStats.parse(EdgeLmNative.lastStatsJson(h))))
            }
            close()
        }
        awaitClose { EdgeLmNative.requestStop(h) }
    }.flowOn(native)

    override suspend fun score(context: String, a: String, b: String): Double = withContext(native) {
        val h = handle
        if (h == 0L) Double.NaN else EdgeLmNative.scorePair(h, context, a, b)
    }

    /** Time of the last native call (prefill only for [score]). */
    suspend fun lastStats(): GenStats = withContext(native) {
        GenStats.parse(EdgeLmNative.lastStatsJson(handle))
    }

    override fun stop() {
        val h = handle
        if (h != 0L) EdgeLmNative.requestStop(h)
    }

    override fun close() {
        val h = handle
        handle = 0L
        if (h != 0L) kotlinx.coroutines.runBlocking(native) { EdgeLmNative.freeModel(h) }
    }

    private fun errorText(code: Int) = when (code) {
        -3 -> "The prompt is too long for the 512-token context."
        -4 -> "The model could not read the prompt."
        else -> "Generation failed (code $code)."
    }
}
