package dev.edgelm.story

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class GameUiState(
    val frame: Frame? = null,
    val baseline: Double? = null,
    val clues: List<Clue> = emptyList(),
    val draft: String = "",
    val rejection: String? = null,
    val isScoring: Boolean = false,
    val error: String? = null,
    val lastScoreMs: Double? = null,
) {
    /** Rope position: relative score of the latest clue context (0 before any clue). */
    val relative: Double get() = clues.lastOrNull()?.score ?: 0.0
    val nextTeam: Team get() = GameRules.nextTeam(clues)
    val isOver: Boolean get() = GameRules.isOver(clues)
    val winner: Team? get() = if (isOver) GameRules.winner(relative) else null
}

/** Tug of Words state (ADR-026). A rejected clue costs no turn; scoring is relative (s - s0). */
class GameViewModel(
    private val engine: Engine,
    private val scope: CoroutineScope,
    private val pool: List<Frame>,
    private val pick: (Int) -> Int = { n -> (0 until n).random() },
    private val clock: () -> Long = { System.nanoTime() },
) {
    private val _state = MutableStateFlow(GameUiState())
    val state: StateFlow<GameUiState> = _state

    fun newRound() {
        if (pool.isEmpty()) return
        val f = pool[pick(pool.size)]
        _state.value = GameUiState(frame = f, isScoring = true)
        scope.launch {
            val loaded = engine.ensureLoaded()
            if (loaded.isFailure) {
                _state.update { it.copy(isScoring = false, error = loaded.exceptionOrNull()?.message) }
                return@launch
            }
            val s0 = engine.score(f.frame, f.a, f.b)
            _state.update {
                if (s0.isNaN()) it.copy(isScoring = false, error = "This frame could not be scored.")
                else it.copy(baseline = s0, isScoring = false)
            }
        }
    }

    fun setDraft(text: String) = _state.update { it.copy(draft = text, rejection = null) }

    fun submit() {
        val st = _state.value
        val f = st.frame ?: return
        val s0 = st.baseline ?: return
        if (st.isScoring || st.isOver) return
        when (val c = GameRules.check(st.draft, f)) {
            ClueCheck.Empty -> return _state.update { it.copy(rejection = "Write a clue first.") }
            ClueCheck.TooLong -> return _state.update {
                it.copy(rejection = "Keep it under ${GameRules.MAX_CLUE_CHARS} characters.")
            }
            is ClueCheck.Leak -> return _state.update {
                it.copy(rejection = "No using \"${c.word}\" (or a word that starts or ends with it).")
            }
            ClueCheck.Ok -> Unit
        }
        val text = st.draft.trim()
        val team = st.nextTeam
        _state.update { it.copy(isScoring = true, rejection = null) }
        scope.launch {
            val t0 = clock()
            val ctx = GameRules.context(st.clues.map { it.text } + text, f)
            val s = engine.score(ctx, f.a, f.b)
            val ms = (clock() - t0) / 1e6
            _state.update {
                if (s.isNaN()) it.copy(isScoring = false, error = "That clue could not be scored (too long?).")
                else it.copy(clues = it.clues + Clue(team, text, s - s0), draft = "", isScoring = false,
                             lastScoreMs = ms)
            }
        }
    }
}
