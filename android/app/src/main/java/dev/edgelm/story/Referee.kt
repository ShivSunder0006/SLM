package dev.edgelm.story

import kotlin.math.abs

/** Team names on screen (ADR-027); the code keeps A and B. */
val Team.label: String get() = if (this == Team.A) "Bears" else "Foxes"

fun Frame.word(team: Team): String = if (team == Team.A) a else b

/**
 * What the frog referee says beside the scene. A rejected clue is answered in the clue form instead,
 * which the keyboard never covers. Plain functions of the state, so JVM tests cover the wording.
 */
object Referee {
    fun line(st: GameUiState): String {
        val f = st.frame ?: return ""
        return when {
            st.error != null -> st.error
            st.baseline == null -> "Getting ready…"
            st.isScoring -> "Reading the clues…"
            st.clues.isEmpty() -> "Even start! Write a clue that makes your word the natural next word."
            GameRules.tooClose(st.relative) -> "In the mud! Too close to call."
            else -> "Pulling toward \"${f.word(if (st.relative > 0) Team.A else Team.B)}\"."
        }
    }

    fun headline(st: GameUiState): String {
        val w = st.winner ?: return "It's a draw!"
        return if (GameRules.tooClose(st.relative)) "${w.label}, just barely!" else "${w.label} win!"
    }

    fun verdict(st: GameUiState): String {
        val w = st.winner ?: return "The rope ended exactly where it started."
        return if (GameRules.tooClose(st.relative)) "The rope stopped in the mud. Too close to call it a real win."
        else "The clues pulled it to \"${st.frame?.word(w)}\"."
    }

    /** The team to celebrate: none for a draw or a finish inside the "too close to call" zone. */
    fun clearWinner(st: GameUiState): Team? = st.winner?.takeUnless { GameRules.tooClose(st.relative) }

    /** Confetti pieces: more for a stronger pull, none without a clear winner. */
    fun confetti(st: GameUiState): Int =
        if (clearWinner(st) == null) 0 else (14 + 14 * abs(st.relative).coerceAtMost(4.0)).toInt()

    /** How far each clue moved the rope, in nats: positive toward team A. */
    fun pulls(clues: List<Clue>): List<Double> =
        clues.mapIndexed { i, c -> c.score - if (i == 0) 0.0 else clues[i - 1].score }

    fun pullText(pull: Double): String = when {
        abs(pull) < 0.05 -> "No pull"
        pull > 0 -> "Pulled toward the ${Team.A.label}"
        else -> "Pulled toward the ${Team.B.label}"
    }
}
