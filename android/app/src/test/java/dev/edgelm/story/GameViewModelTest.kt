package dev.edgelm.story

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class GameViewModelTest {
    private val frame = Frame("t1", "Mia slowly opened the", "box", "door")

    @Test fun fullGameWithRelativeScoringAndRejectedClue() = runTest(StandardTestDispatcher()) {
        // s0 = 1.0; each "gift" clue adds 1.0, each "knock" clue subtracts 0.5.
        val engine = FakeEngine(scores = { ctx ->
            1.0 + Regex("gift").findAll(ctx).count() - 0.5 * Regex("knock").findAll(ctx).count()
        })
        val vm = GameViewModel(engine, TestScope(testScheduler), listOf(frame), pick = { 0 })
        vm.newRound(); advanceUntilIdle()
        assertEquals(1.0, vm.state.value.baseline!!, 0.0)

        vm.setDraft("There was a boxy gift."); vm.submit(); advanceUntilIdle()
        assertNotNull(vm.state.value.rejection)              // leak rejected...
        assertEquals(0, vm.state.value.clues.size)            // ...and it costs no turn
        assertEquals(Team.A, vm.state.value.nextTeam)

        listOf("A gift came.", "A knock came.", "Another gift.", "A knock.", "A gift!", "A knock!")
            .forEach { vm.setDraft(it); vm.submit(); advanceUntilIdle() }
        val st = vm.state.value
        assertTrue(st.isOver)
        assertEquals(listOf(1.0, 0.5, 1.5, 1.0, 2.0, 1.5), st.clues.map { it.score })  // s - s0
        assertEquals(Team.A, st.winner)
        assertEquals("A gift came. A knock came. Another gift. A knock. A gift! A knock! Mia slowly opened the",
                     engine.scoredContexts.last())

        vm.setDraft("one more"); vm.submit(); advanceUntilIdle()
        assertEquals(6, vm.state.value.clues.size)            // no turns after the end
    }

    @Test fun drawWhenScoreReturnsToStart() = runTest(StandardTestDispatcher()) {
        val engine = FakeEngine(scores = { 2.0 })
        val vm = GameViewModel(engine, TestScope(testScheduler), listOf(frame), pick = { 0 })
        vm.newRound(); advanceUntilIdle()
        repeat(6) { vm.setDraft("clue $it"); vm.submit(); advanceUntilIdle() }
        assertTrue(vm.state.value.isOver)
        assertNull(vm.state.value.winner)
    }

    @Test fun handoverAfterEachScoredClueButNotTheLast() = runTest(StandardTestDispatcher()) {
        val vm = GameViewModel(FakeEngine(), TestScope(testScheduler), listOf(frame), pick = { 0 })
        vm.newRound(); advanceUntilIdle()
        assertFalse(vm.state.value.handover)
        vm.setDraft("a box"); vm.submit(); advanceUntilIdle()
        assertFalse("a rejected clue keeps the turn", vm.state.value.handover)
        repeat(6) {
            vm.setDraft("clue $it"); vm.submit(); advanceUntilIdle()
            assertEquals(it < 5, vm.state.value.handover)
            vm.ready()
            assertFalse(vm.state.value.handover)
        }
    }

    @Test fun installProgressIsShownThenCleared() = runTest(StandardTestDispatcher()) {
        val seen = mutableListOf<Float?>()
        lateinit var vm: GameViewModel
        val engine = FakeEngine(installSteps = listOf(0.4f, 1f), onInstall = { seen += vm.state.value.installProgress })
        vm = GameViewModel(engine, TestScope(testScheduler), listOf(frame), pick = { 0 })
        vm.newRound(); advanceUntilIdle()
        assertEquals(listOf(0.4f, null), seen)
        assertNull(vm.state.value.installProgress)
    }

    @Test fun clueErrorClearsOnTheNextClue() = runTest(StandardTestDispatcher()) {
        val engine = FakeEngine(scores = { if ("bad" in it) Double.NaN else 0.0 })
        val vm = GameViewModel(engine, TestScope(testScheduler), listOf(frame), pick = { 0 })
        vm.newRound(); advanceUntilIdle()
        vm.setDraft("bad"); vm.submit(); advanceUntilIdle()
        assertNotNull(vm.state.value.error)
        assertEquals(0, vm.state.value.clues.size)
        vm.setDraft("good"); vm.submit(); advanceUntilIdle()
        assertNull(vm.state.value.error)
        assertEquals(1, vm.state.value.clues.size)
    }

    @Test fun loadErrorIsShown() = runTest(StandardTestDispatcher()) {
        val vm = GameViewModel(FakeEngine(loadError = "no model"), TestScope(testScheduler), listOf(frame))
        vm.newRound(); advanceUntilIdle()
        assertEquals("no model", vm.state.value.error)
    }
}
