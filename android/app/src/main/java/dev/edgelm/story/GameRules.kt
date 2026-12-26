package dev.edgelm.story

import kotlin.math.abs
import kotlin.math.ln

/** One game-pool triple (benchmarks/steering/game_pool.jsonl): a frame and the two pull words. */
data class Frame(val id: String, val frame: String, val a: String, val b: String)

enum class Team { A, B }

sealed interface ClueCheck {
    data object Ok : ClueCheck
    data object Empty : ClueCheck
    data object TooLong : ClueCheck
    data class Leak(val word: String) : ClueCheck
}

data class Clue(val team: Team, val text: String, val score: Double)

/** Tug of Words rules (ADR-026), with no Android or model dependency so JVM tests cover them. */
object GameRules {
    const val MAX_CLUE_CHARS = 120
    const val TURNS_PER_TEAM = 3

    /** Scores within ±ln 2 (odds under 2:1) are shown as too close to call. */
    val CLOSE_ZONE: Double = ln(2.0)

    /** Phase 8b word split: lowercase, then runs of a-z (steering.words). */
    fun words(text: String): List<String> =
        Regex("[a-z]+").findAll(text.lowercase()).map { it.value }.toList()

    /** Phase 8b leak rule (steering.leaks): a word that starts or ends with the target. */
    fun leaks(text: String, target: String): Boolean {
        val t = target.lowercase()
        return words(text).any { it.startsWith(t) || it.endsWith(t) }
    }

    fun check(clue: String, frame: Frame): ClueCheck {
        val c = clue.trim()
        return when {
            c.isEmpty() -> ClueCheck.Empty
            c.length > MAX_CLUE_CHARS -> ClueCheck.TooLong
            leaks(c, frame.a) -> ClueCheck.Leak(frame.a)
            leaks(c, frame.b) -> ClueCheck.Leak(frame.b)
            else -> ClueCheck.Ok
        }
    }

    /** What the model reads: every clue so far, then the frame (Phase 8b context layout). */
    fun context(clues: List<String>, frame: Frame): String =
        (clues.map { it.trim() } + frame.frame).joinToString(" ")

    fun nextTeam(clues: List<Clue>): Team = if (clues.size % 2 == 0) Team.A else Team.B

    fun isOver(clues: List<Clue>, turnsPerTeam: Int = TURNS_PER_TEAM): Boolean =
        clues.size >= 2 * turnsPerTeam

    /** Winner from the final relative score: positive pulls to a (team A), zero is a draw. */
    fun winner(relative: Double): Team? = when {
        relative > 0 -> Team.A
        relative < 0 -> Team.B
        else -> null
    }

    fun tooClose(relative: Double): Boolean = abs(relative) <= CLOSE_ZONE
}

/** Parses game_pool.jsonl lines (only the fields the app needs). */
object GamePool {
    private fun field(line: String, key: String): String =
        Regex("\"$key\":\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").find(line)?.groupValues?.get(1)
            ?.replace("\\\"", "\"")?.replace("\\\\", "\\")
            ?: error("missing $key in game pool line")

    fun parse(jsonl: String): List<Frame> = jsonl.lineSequence().filter { it.isNotBlank() }.map {
        Frame(field(it, "id"), field(it, "frame"), field(it, "a"), field(it, "b"))
    }.toList()
}
