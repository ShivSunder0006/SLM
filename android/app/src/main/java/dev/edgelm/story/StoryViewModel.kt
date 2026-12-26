package dev.edgelm.story

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class StoryUiState(
    val prompt: String = "",
    val text: String = "",
    /** The player's first line, at the start of [text]. The rest is the model's. */
    val opening: String = "",
    val ending: Ending? = null,
    /** First-run model copy, 0..1; null when no copy is running. */
    val installProgress: Float? = null,
    val isGenerating: Boolean = false,
    val stats: GenStats? = null,
    val error: String? = null,
    val params: GenerationParams = GenerationParams(),
)

/** Why a story stopped: the model ended it, or it ran out of room. Null if stopped by hand. */
enum class Ending {
    TheEnd, OutOfRoom;

    companion object {
        /** The JNI loop stops at the token limit or when the 512-token context is full. */
        fun of(stats: GenStats, maxTokens: Int, nCtx: Int = 512): Ending =
            if (stats.nGen >= maxTokens || stats.nPrompt + stats.nGen >= nCtx) OutOfRoom else TheEnd
    }
}

/** Story continuation screen state (roadmap Phase 10). Plain class so JVM tests can drive it. */
class StoryViewModel(private val engine: Engine, private val scope: CoroutineScope) {
    private val _state = MutableStateFlow(StoryUiState())
    val state: StateFlow<StoryUiState> = _state
    private var job: Job? = null

    fun setPrompt(p: String) = _state.update { it.copy(prompt = p) }
    fun setParams(p: GenerationParams) = _state.update { it.copy(params = p) }

    fun generate() {
        if (_state.value.isGenerating) return
        val prompt = _state.value.prompt.trim()
        if (prompt.isEmpty()) return
        _state.update { it.copy(text = prompt, opening = prompt, isGenerating = true, stats = null, ending = null, error = null) }
        val params = _state.value.params
        job = scope.launch {
            val loaded = engine.ensureLoaded { p ->
                _state.update { it.copy(installProgress = p.takeIf { it < 1f }) }
            }
            if (loaded.isFailure) {
                _state.update { it.copy(isGenerating = false, installProgress = null, error = loaded.exceptionOrNull()?.message) }
                return@launch
            }
            engine.generate(prompt, params).collect { ev ->
                when (ev) {
                    is GenEvent.Token -> _state.update { it.copy(text = it.text + ev.text) }
                    is GenEvent.Done -> _state.update {
                        it.copy(isGenerating = false, stats = ev.stats, ending = Ending.of(ev.stats, params.maxTokens))
                    }
                    is GenEvent.Error -> _state.update { it.copy(isGenerating = false, error = ev.message) }
                }
            }
            _state.update { it.copy(isGenerating = false) }
        }
    }

    /** Stops native decoding and cancels the job, so a Stop pressed before decoding starts still counts. */
    fun stop() {
        engine.stop()
        job?.cancel()
        _state.update { it.copy(isGenerating = false) }
    }
}
