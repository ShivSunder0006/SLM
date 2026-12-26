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
    val isGenerating: Boolean = false,
    val stats: GenStats? = null,
    val error: String? = null,
    val params: GenerationParams = GenerationParams(),
)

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
        _state.update { it.copy(text = prompt, isGenerating = true, stats = null, error = null) }
        job = scope.launch {
            val loaded = engine.ensureLoaded()
            if (loaded.isFailure) {
                _state.update { it.copy(isGenerating = false, error = loaded.exceptionOrNull()?.message) }
                return@launch
            }
            engine.generate(prompt, _state.value.params).collect { ev ->
                when (ev) {
                    is GenEvent.Token -> _state.update { it.copy(text = it.text + ev.text) }
                    is GenEvent.Done -> _state.update { it.copy(isGenerating = false, stats = ev.stats) }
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
