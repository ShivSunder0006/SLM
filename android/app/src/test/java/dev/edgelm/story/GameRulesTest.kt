package dev.edgelm.story

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GameRulesTest {
    private val frame = Frame("t1", "Mia slowly opened the", "box", "door")

    @Test fun leakRuleMatchesPhase8bCases() {
        // The same cases as tests/test_steering.py::test_leaks and the frame-drafting fixes.
        assertTrue(GameRules.leaks("She opened the boxes.", "box"))
        assertTrue(GameRules.leaks("The doorbell rang.", "door"))
        assertTrue(GameRules.leaks("It was a hazelnut.", "nut"))
        assertTrue(GameRules.leaks("Box it up.", "box"))
        assertTrue(GameRules.leaks("Be careful.", "car"))
        assertTrue(GameRules.leaks("It was warm.", "arm"))
        assertTrue(GameRules.leaks("Ben climbed up.", "bed"))
        assertFalse(GameRules.leaks("She ate an apple.", "box"))
    }

    @Test fun cluesAreCheckedBeforeScoring() {
        assertEquals(ClueCheck.Empty, GameRules.check("   ", frame))
        assertEquals(ClueCheck.TooLong, GameRules.check("a".repeat(GameRules.MAX_CLUE_CHARS + 1), frame))
        assertEquals(ClueCheck.Ok, GameRules.check("a".repeat(GameRules.MAX_CLUE_CHARS), frame))
        assertEquals(ClueCheck.Leak("box"), GameRules.check("A big boxy gift.", frame))
        assertEquals(ClueCheck.Leak("door"), GameRules.check("Someone at the DOOR!", frame))
        assertEquals(ClueCheck.Ok, GameRules.check("It was her birthday. 🎁", frame))
    }

    @Test fun contextIsCluesThenFrame() {
        assertEquals("It rained. Grandpa came. Mia slowly opened the",
                     GameRules.context(listOf(" It rained. ", "Grandpa came."), frame))
        assertEquals("Mia slowly opened the", GameRules.context(emptyList(), frame))
    }

    @Test fun turnsAlternateAndEndAfterThreeEach() {
        val clues = mutableListOf<Clue>()
        repeat(6) { i ->
            assertFalse(GameRules.isOver(clues))
            assertEquals(if (i % 2 == 0) Team.A else Team.B, GameRules.nextTeam(clues))
            clues += Clue(GameRules.nextTeam(clues), "c$i", 0.0)
        }
        assertTrue(GameRules.isOver(clues))
    }

    @Test fun winnerAndDraw() {
        assertEquals(Team.A, GameRules.winner(0.01))
        assertEquals(Team.B, GameRules.winner(-2.0))
        assertNull(GameRules.winner(0.0))
        assertTrue(GameRules.tooClose(0.69))
        assertFalse(GameRules.tooClose(0.70))
    }

    @Test fun poolLinesParse() {
        val line = """{"id": "t001", "frame": "Mia's mom said \"hi\" to the", "a": "box", "b": "door", "clues_a": ["x"]}"""
        assertEquals(listOf(Frame("t001", "Mia's mom said \"hi\" to the", "box", "door")), GamePool.parse(line + "\n"))
    }
}
