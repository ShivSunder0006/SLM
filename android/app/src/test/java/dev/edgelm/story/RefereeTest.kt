package dev.edgelm.story

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RefereeTest {
    private val frame = Frame("t1", "Leo looked up at the", "moon", "sun")
    private fun game(vararg scores: Double) = GameUiState(
        frame = frame, baseline = 0.0,
        clues = scores.mapIndexed { i, s -> Clue(if (i % 2 == 0) Team.A else Team.B, "clue $i", s) },
    )

    @Test fun lineFollowsTheRope() {
        assertEquals("Pulling toward \"moon\".", Referee.line(game(1.0)))
        assertEquals("Pulling toward \"sun\".", Referee.line(game(1.0, -1.0)))
        assertEquals("In the mud! Too close to call.", Referee.line(game(0.6)))
        assertEquals("Reading the clues…", Referee.line(game(1.0).copy(isScoring = true)))
        assertEquals("oops", Referee.line(game(1.0).copy(error = "oops")))
    }

    @Test fun closeFinishIsNotCalledAWin() {
        assertEquals("Bears win!", Referee.headline(game(0.0, 0.0, 0.0, 0.0, 0.0, 2.0)))
        assertEquals("Foxes win!", Referee.headline(game(0.0, 0.0, 0.0, 0.0, 0.0, -2.0)))
        val close = game(0.0, 0.0, 0.0, 0.0, 0.0, 0.69)
        assertEquals("Bears, just barely!", Referee.headline(close))
        assertEquals("The rope stopped in the mud. Too close to call it a real win.", Referee.verdict(close))
        assertEquals("It's a draw!", Referee.headline(game(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    }

    @Test fun onlyAClearWinIsCelebrated() {
        fun end(s: Double) = game(0.0, 0.0, 0.0, 0.0, 0.0, s)
        assertEquals(Team.B, Referee.clearWinner(end(-0.8)))
        for (s in listOf(0.0, 0.69, -0.69)) {
            assertNull(Referee.clearWinner(end(s)))
            assertEquals(0, Referee.confetti(end(s)))
        }
        assertNull("not before the end", Referee.clearWinner(game(3.0)))
        assertEquals(listOf(28, 42, 70, 70), listOf(1.0, -2.0, 4.0, 9.0).map { Referee.confetti(end(it)) })
    }

    @Test fun cuesFollowStateChanges() {
        val a = game(1.0)
        assertEquals(Cue.Pull, Cue.between(a, game(1.0, 0.5)))
        assertEquals(Cue.Rejected, Cue.between(a, a.copy(rejection = "no")))
        assertNull(Cue.between(a.copy(rejection = "no"), a.copy(rejection = "no", draft = "x")))
        assertNull(Cue.between(a.copy(rejection = "no"), a))
        assertNull("a new round is silent", Cue.between(game(1.0, 0.5), game()))
    }

    @Test fun pullsAreDifferencesBetweenClues() {
        assertEquals(listOf(1.5, -1.0, 0.0), Referee.pulls(game(1.5, 0.5, 0.5).clues))
        assertEquals(listOf("Pulled toward the Bears", "Pulled toward the Foxes", "No pull"),
                     Referee.pulls(game(1.5, 0.5, 0.5).clues).map(Referee::pullText))
    }
}
