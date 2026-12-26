package dev.edgelm.story

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class StoryViewModelTest {
    @Test fun idleGeneratingDone() = runTest(StandardTestDispatcher()) {
        val vm = StoryViewModel(FakeEngine(), TestScope(testScheduler))
        vm.setPrompt("Hi.")
        vm.generate()
        assertEquals(true, vm.state.value.isGenerating)
        advanceUntilIdle()
        val st = vm.state.value
        assertFalse(st.isGenerating)
        assertEquals("Hi.Once upon a time", st.text)
        assertEquals(4, st.stats!!.nGen)
    }

    @Test fun stopHaltsTheStream() = runTest(StandardTestDispatcher()) {
        val engine = FakeEngine(tokens = List(100) { " t$it" })
        val vm = StoryViewModel(engine, TestScope(testScheduler))
        vm.setPrompt("Go")
        vm.generate()
        vm.stop()
        advanceUntilIdle()
        assertFalse(vm.state.value.isGenerating)
        assertEquals("Go", vm.state.value.text)
    }

    @Test fun endingSaysWhyTheStoryStopped() = runTest(StandardTestDispatcher()) {
        fun run(max: Int): StoryUiState {
            val vm = StoryViewModel(FakeEngine(), TestScope(testScheduler))
            vm.setPrompt("  Hi. ")
            vm.setParams(GenerationParams(maxTokens = max))
            vm.generate()
            testScheduler.advanceUntilIdle()
            return vm.state.value
        }
        assertEquals("Hi.", run(300).opening)
        assertEquals(Ending.TheEnd, run(300).ending)
        assertEquals(Ending.OutOfRoom, run(2).ending)
        assertEquals(Ending.OutOfRoom, Ending.of(GenStats(200, 1.0, 312, 1.0), 480))
    }

    @Test fun stoppedStoryHasNoEnding() = runTest(StandardTestDispatcher()) {
        val vm = StoryViewModel(FakeEngine(), TestScope(testScheduler))
        vm.setPrompt("Go"); vm.generate(); vm.stop(); advanceUntilIdle()
        assertEquals(null, vm.state.value.ending)
    }

    @Test fun installProgressIsShownThenCleared() = runTest(StandardTestDispatcher()) {
        val seen = mutableListOf<Float?>()
        lateinit var vm: StoryViewModel
        vm = StoryViewModel(
            FakeEngine(installSteps = listOf(0.4f, 1f), onInstall = { seen += vm.state.value.installProgress }),
            TestScope(testScheduler),
        )
        vm.setPrompt("Go"); vm.generate(); advanceUntilIdle()
        assertEquals(listOf(0.4f, null), seen)
    }

    @Test fun errorSurfaced() = runTest(StandardTestDispatcher()) {
        val vm = StoryViewModel(FakeEngine(loadError = "model missing"), TestScope(testScheduler))
        vm.setPrompt("Hi")
        vm.generate()
        advanceUntilIdle()
        assertNotNull(vm.state.value.error)
        assertFalse(vm.state.value.isGenerating)
    }
}
