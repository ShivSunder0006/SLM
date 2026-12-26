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
    /** First-run model copy, 0..1; null when no copy is running. */
    val installProgress: Float? = null,
    /** The phone should go to [nextTeam] before the next clue. Display only: rules ignore it. */
    val handover: Boolean = false,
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
            val loaded = engine.ensureLoaded { p ->
                _state.update { it.copy(installProgress = p.takeIf { it < 1f }) }
            }
            if (loaded.isFailure) {
                _state.update { it.copy(isScoring = false, installProgress = null, error = loaded.exceptionOrNull()?.message) }
                return@launch
            }
            val s0 = engine.score(f.frame, f.a, f.b)
            _state.update {
                if (s0.isNaN()) it.copy(isScoring = false, error = "This frame could not be scored.")
                else it.copy(baseline = s0, isScoring = false)
            }
        }
    }

    /** The next team has the phone. */
    fun ready() = _state.update { it.copy(handover = false) }

    fun setDraft(text: String) = _state.update { it.copy(draft = text, rejection = null) }

    fun submit() {
        val st = _state.value
        val f = st.frame ?: return
        val s0 = st.baseline ?: return
        if (st.isScoring || st.isOver) return
        when (val c = GameRules.check(st.draft, f)) {
            ClueCheck.Empty -> return _state.update { it.copy(rejection = "Write a clue first.") }
            ClueCheck.TooLong -> return _state.update {
                it.copy(rejection = "Keep it under ${GameRules.MAX_CLUE_CHARS} characters. You keep your turn.")
            }
            is ClueCheck.Leak -> return _state.update {
                it.copy(rejection = "Ribbit! \"${c.word}\" is off limits, and so are words that start or " +
                    "end with it. You keep your turn.")
            }
            ClueCheck.Ok -> Unit
        }
        val text = st.draft.trim()
        val team = st.nextTeam
        _state.update { it.copy(isScoring = true, rejection = null, error = null, handover = false) }
        scope.launch {
            val t0 = clock()
            val ctx = GameRules.context(st.clues.map { it.text } + text, f)
            val s = engine.score(ctx, f.a, f.b)
            val ms = (clock() - t0) / 1e6
            _state.update {
                if (s.isNaN()) it.copy(isScoring = false, error = "That clue could not be scored (too long?).")
                else {
                    val clues = it.clues + Clue(team, text, s - s0)
                    it.copy(clues = clues, draft = "", isScoring = false, lastScoreMs = ms,
                            handover = !GameRules.isOver(clues))
                }
            }
        }
    }
}
