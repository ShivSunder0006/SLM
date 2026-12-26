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

    @Test fun errorSurfaced() = runTest(StandardTestDispatcher()) {
        val vm = StoryViewModel(FakeEngine(loadError = "model missing"), TestScope(testScheduler))
        vm.setPrompt("Hi")
        vm.generate()
        advanceUntilIdle()
        assertNotNull(vm.state.value.error)
        assertFalse(vm.state.value.isGenerating)
    }
}
