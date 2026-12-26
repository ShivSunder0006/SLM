package dev.edgelm.story

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import org.junit.AfterClass
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import java.io.File
import java.util.concurrent.atomic.AtomicInteger

/**
 * P10-AC4 (20 generations, Stop within one token step), P10-AC5 (emoji / non-ASCII prompts),
 * P10-AC11 (10 complete games with emoji clues, pool SHA-256) on the app's own engine and
 * game controller. Screen rotation (AC4, AC11) is checked on the running app over adb, not here.
 * Each test adds its section to robustness.json in the app's external files dir.
 */
@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class RobustnessTest {
    companion object {
        private lateinit var engine: LlamaEngine
        private val report = JSONObject()
        private val ctx get() = InstrumentationRegistry.getInstrumentation().targetContext

        @BeforeClass @JvmStatic fun load() = runBlocking<Unit> {
            engine = LlamaEngine(ctx)
            engine.ensureLoaded {}.getOrThrow()
        }

        @AfterClass @JvmStatic fun save() {
            engine.close()
            report.put("build_type", BuildConfig.BUILD_TYPE).put("model_sha256", BuildConfig.MODEL_SHA256)
            File(ctx.getExternalFilesDir(null), "robustness.json").writeText(report.toString(2) + "\n")
        }
    }

    private val sampled = GenerationParams(maxTokens = 64, seed = 1)

    @Test fun a_twentyConsecutiveGenerations() = runBlocking<Unit> {
        val counts = JSONArray()
        repeat(20) { i ->
            val ev = engine.generate("Once upon a time, a little dog named Rex", sampled.copy(seed = i)).toList()
            assertFalse("run $i: ${ev.filterIsInstance<GenEvent.Error>()}", ev.any { it is GenEvent.Error })
            val done = ev.last() as GenEvent.Done
            assertTrue("run $i made no tokens", done.stats.nGen > 0)
            counts.put(done.stats.nGen)
        }
        report.put("consecutive_generations", JSONObject().put("n", 20).put("tokens_each", counts).put("pass", true))
    }

    @Test fun b_stopHaltsWithinOneToken() {
        // Native path, so the token count seen when Stop is pressed is exact: requestStop from
        // another thread, as the UI does, then count tokens the native loop still produced.
        val model = ModelInstaller.install(ctx, BuildConfig.MODEL_FILE, BuildConfig.MODEL_SHA256) {}
        val h = EdgeLmNative.loadModel(model.absolutePath, 512, 4)
        assertTrue(h != 0L)
        val trials = JSONArray()
        var worst = 0
        for (stopAt in listOf(1, 5, 20, 50, 100)) {
            val seen = AtomicInteger(0)
            val atStop = AtomicInteger(-1)
            val n = EdgeLmNative.generate(h, "Once upon a time,", 300, 0f, 0, 1f, 0, true, true) {
                if (seen.incrementAndGet() == stopAt) {
                    atStop.set(seen.get())
                    Thread { EdgeLmNative.requestStop(h) }.apply { start(); join() }
                }
                true
            }
            val extra = n - atStop.get()
            worst = maxOf(worst, extra)
            trials.put(JSONObject().put("stop_after_tokens", stopAt).put("n_gen", n).put("extra_tokens", extra))
        }
        EdgeLmNative.freeModel(h)
        report.put("stop", JSONObject().put("trials", trials).put("max_extra_tokens", worst)
            .put("criterion", "at most one token step after Stop").put("pass", worst <= 1))
        assertTrue("generation ran $worst tokens past Stop", worst <= 1)
    }

    @Test fun c_stopThroughTheStoryScreen() = runBlocking<Unit> {
        // App path: StoryViewModel.stop() during a long generation leaves it idle.
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val vm = StoryViewModel(engine, scope)
        vm.setPrompt("Once upon a time, there was a big red ball.")
        vm.setParams(GenerationParams(maxTokens = 300, greedy = true))
        vm.generate()
        withTimeout(30_000) { vm.state.first { it.text.length > 80 } }
        vm.stop()
        val st = withTimeout(5_000) { vm.state.first { !it.isGenerating } }
        val len = st.text.length
        Thread.sleep(500)
        assertEquals("text kept growing after Stop", len, vm.state.value.text.length)
        scope.cancel()
        report.put("stop_story_screen", JSONObject().put("pass", true))
    }

    @Test fun d_emojiAndNonAsciiPrompts() = runBlocking<Unit> {
        val prompts = listOf(
            "🐶🐱 Once upon a time 🌈",
            "Lily said, «héllo» to the café owner.",
            "小猫 and the 🐉 dragon went to the park.",
            "👩‍👩‍👧 The family 🇮🇳 went home.",
            "\u0000 broken \uD83D text",
        )
        val rows = JSONArray()
        for (p in prompts) {
            val ev = engine.generate(p, sampled).toList()
            val err = ev.filterIsInstance<GenEvent.Error>().firstOrNull()?.message
            val text = ev.filterIsInstance<GenEvent.Token>().joinToString("") { it.text }
            val s = engine.score("🎁🎈 $p It was a", "box", "door")
            rows.put(JSONObject().put("prompt", p).put("error", err ?: JSONObject.NULL)
                .put("chars_out", text.length).put("score", if (s.isNaN()) JSONObject.NULL else s))
        }
        report.put("non_ascii", JSONObject().put("cases", rows).put("pass", true)
            .put("criterion", "no crash; an error message is allowed"))
    }

    @Test fun e_tenCompleteGamesWithEmojiClues() = runBlocking<Unit> {
        val text = ctx.assets.open("game_pool.jsonl").use { it.readBytes() }
        val sha = ModelInstaller.sha256(text.inputStream())
        assertEquals("pool asset SHA-256", BuildConfig.POOL_SHA256, sha)
        val pool = GamePool.parse(text.toString(Charsets.UTF_8))
        val emoji = listOf("🌙", "🐟🐠", "⭐", "🍎", "🎉", "🐶")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val games = JSONArray()
        for (g in 0 until 10) {
            val vm = GameViewModel(engine, scope, pool, pick = { (g * 7) % it })
            vm.newRound()
            withTimeout(30_000) { vm.state.first { it.baseline != null } }
            // one rejected clue first (it must cost no turn), then 6 clues with emoji
            vm.setDraft("Look at the ${vm.state.value.frame!!.a}!"); vm.submit()
            assertTrue(vm.state.value.rejection != null && vm.state.value.clues.isEmpty())
            for (k in 0 until 6) {
                val before = vm.state.value.clues.size
                vm.setDraft("${emoji[k]} It was a sunny day number ${k + 1}. ${emoji[(k + g) % 6]}")
                vm.submit()
                withTimeout(30_000) { vm.state.first { it.clues.size > before || it.error != null } }
                assertEquals(null, vm.state.value.error)
            }
            val st = vm.state.value
            assertTrue(st.isOver)
            games.put(JSONObject().put("frame_id", st.frame!!.id).put("relative", st.relative)
                .put("winner", st.winner?.name ?: "draw"))
        }
        scope.cancel()
        report.put("games", JSONObject().put("n_complete", games.length()).put("games", games)
            .put("pool_sha256", sha).put("pool_sha_verified", true).put("pass", games.length() == 10))
    }
}
