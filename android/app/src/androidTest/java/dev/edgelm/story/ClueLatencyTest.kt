package dev.edgelm.story

import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * P10-AC10 (ADR-026): time from submitting a clue to the bar moving, over 20 clues.
 *
 * Drives the real GameViewModel + LlamaEngine (the app's code path) with pool clues: rounds on
 * the first pool frames, clues in turn order A1 B1 A2 B2 A3 B3. One warm-up clue, then 20
 * measured. "Bar moving" = the new clue's relative score is in the state the rope is drawn
 * from; the one frame of rendering after that (~8-16 ms at 120/60 Hz) is not measured.
 * Writes clue_latency.json to the app's external files dir.
 */
@RunWith(AndroidJUnit4::class)
class ClueLatencyTest {
    private val nWarmup = 1
    private val nMeasured = 20

    private fun batteryTempC(ctx: android.content.Context): Double {
        val i = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        return (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1) / 10.0
    }

    @Test
    fun clueToBarLatency() = runBlocking {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val pm = ctx.getSystemService(PowerManager::class.java)
        val pool = GamePool.parse(ctx.assets.open("game_pool.jsonl").bufferedReader().readText())
        val clues = ctx.assets.open("game_pool.jsonl").bufferedReader().readLines()
            .filter { it.isNotBlank() }.map { JSONObject(it) }
        val engine = LlamaEngine(ctx)
        engine.ensureLoaded {}.getOrThrow()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val tempStart = batteryTempC(ctx)
        val thermalStart = pm.currentThermalStatus

        var round = 0
        val vm = GameViewModel(engine, scope, pool, pick = { round - 1 })
        val rows = JSONArray()
        val ms = ArrayList<Double>()
        val total = nWarmup + nMeasured
        var done = 0
        while (done < total) {
            round++
            vm.newRound()
            withTimeout(30_000) { vm.state.first { it.baseline != null } }
            val j = clues[round - 1]
            val ca = j.getJSONArray("clues_a")
            val cb = j.getJSONArray("clues_b")
            for (k in 0 until GameRules.TURNS_PER_TEAM * 2) {
                if (done >= total) break
                val text = if (k % 2 == 0) ca.getString(k / 2) else cb.getString(k / 2)
                vm.setDraft(text)
                delay(200) // idle gap, like a player between turns
                val before = vm.state.value.clues.size
                val t0 = System.nanoTime()
                vm.submit()
                val st = withTimeout(30_000) { vm.state.first { it.clues.size > before } }
                val wall = (System.nanoTime() - t0) / 1e6
                val ctxText = GameRules.context(st.clues.map { it.text }, st.frame!!)
                if (done >= nWarmup) {
                    ms += wall
                    rows.put(JSONObject().put("frame_id", st.frame!!.id).put("turn", k + 1)
                        .put("clue", text).put("submit_to_state_ms", wall)
                        .put("score_ms", st.lastScoreMs ?: Double.NaN)
                        .put("context_chars", ctxText.length)
                        .put("relative", st.relative))
                }
                done++
            }
        }
        scope.cancel()
        engine.close()
        assertEquals(nMeasured, ms.size)

        val sorted = ms.sorted()
        fun q(p: Double): Double {
            val x = p * (sorted.size - 1)
            val lo = x.toInt()
            val hi = minOf(lo + 1, sorted.size - 1)
            return sorted[lo] + (sorted[hi] - sorted[lo]) * (x - lo)
        }
        val airplane = Settings.Global.getInt(ctx.contentResolver, Settings.Global.AIRPLANE_MODE_ON, 0) == 1
        val out = JSONObject()
            .put("metric", "clue submit -> new relative score in the rope's state (P10-AC10)")
            .put("n_warmup", nWarmup).put("n_measured", nMeasured)
            .put("median_ms", q(0.5)).put("p25_ms", q(0.25)).put("p75_ms", q(0.75))
            .put("iqr_ms", q(0.75) - q(0.25)).put("min_ms", sorted.first()).put("max_ms", sorted.last())
            .put("not_measured", "the rope's redraw after the state change (one display frame)")
            .put("target_1s", "[ESTIMATE] target from ADR-026, not thresholded")
            .put("build_type", BuildConfig.BUILD_TYPE).put("threads", 4)
            .put("model_sha256", BuildConfig.MODEL_SHA256)
            .put("device", JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                .put("soc", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else JSONObject.NULL)
                .put("android", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT))
            .put("conditions", JSONObject().put("airplane_mode", airplane)
                .put("battery_temp_c_start", tempStart).put("battery_temp_c_end", batteryTempC(ctx))
                .put("thermal_status_start", thermalStart).put("thermal_status_end", pm.currentThermalStatus)
                .put("screen_interactive", pm.isInteractive))
            .put("clues", rows)
        File(ctx.getExternalFilesDir(null), "clue_latency.json").writeText(out.toString(2) + "\n")
    }
}
