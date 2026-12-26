package dev.edgelm.story

import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.provider.Settings
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * P10-AC6, roadmap Phase 10 step 9 (profiling protocol): for 2 and 4 threads, a short (~10
 * token) and a 128-token prompt, one warm-up then 5 measured runs of 256 new tokens with
 * greedy decoding (EOS ignored so every run decodes 256). Records prefill and decode tok/s
 * (median, IQR), PSS (Debug.MemoryInfo, the counter `dumpsys meminfo` shows as TOTAL PSS)
 * with the model loaded, and the conditions. Writes profile.json to the app's external files dir.
 * Calls the JNI bridge directly, the same calls LlamaEngine makes.
 */
@RunWith(AndroidJUnit4::class)
class ProfileTest {
    private val nWarmup = 1
    private val nRuns = 5
    private val newTokens = 256
    private val shortPrompt = "Once upon a time, there was a little cat."
    private val longText =
        "Once upon a time, in a small town near the sea, there lived a little girl named Lily. " +
            "Lily loved to walk on the beach with her mom and her dog, Max. Every morning they " +
            "looked for shells and pretty stones in the sand. One day, Lily found a big blue " +
            "shell that was shiny and smooth. She held it up to her ear and heard the sound of " +
            "the waves. \"Mom, the shell is singing!\" she said. Her mom smiled and said, \"It " +
            "is the song of the sea.\" Max barked and ran in circles. Then the sky turned gray " +
            "and the wind began to blow. Lily held her shell tight. They ran home before the " +
            "rain came down. At home, Lily put the shell on her window so she could hear the " +
            "sea every night before she went to sleep. She dreamed of boats and fish and stars."

    private fun median(x: List<Double>) = quantile(x, 0.5)
    private fun quantile(x: List<Double>, p: Double): Double {
        val s = x.sorted()
        val i = p * (s.size - 1)
        val lo = i.toInt()
        val hi = minOf(lo + 1, s.size - 1)
        return s[lo] + (s[hi] - s[lo]) * (i - lo)
    }

    private fun stats(x: List<Double>) = JSONObject().put("median", median(x))
        .put("p25", quantile(x, 0.25)).put("p75", quantile(x, 0.75))
        .put("iqr", quantile(x, 0.75) - quantile(x, 0.25)).put("runs", JSONArray(x))

    private fun batteryTempC(ctx: android.content.Context): Double {
        val i = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        return (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1) / 10.0
    }

    private fun pssMb(): Double {
        val m = Debug.MemoryInfo()
        Debug.getMemoryInfo(m)
        return m.totalPss / 1024.0
    }

    /** The longest word prefix of [longText] with at most [target] tokens (BOS included). */
    private fun promptOf(h: Long, target: Int): String {
        val words = longText.split(" ")
        var best = words[0]
        for (n in 1..words.size) {
            val p = words.take(n).joinToString(" ")
            if (EdgeLmNative.tokenCount(h, p, true) <= target) best = p else break
        }
        return best
    }

    @Test
    fun profile() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val pm = ctx.getSystemService(PowerManager::class.java)
        val model = ModelInstaller.install(ctx, BuildConfig.MODEL_FILE, BuildConfig.MODEL_SHA256) {}
        EdgeLmNative.init(ctx.applicationInfo.nativeLibraryDir)
        val pssBefore = pssMb()
        val conditions = JSONObject()
            .put("airplane_mode", Settings.Global.getInt(ctx.contentResolver, Settings.Global.AIRPLANE_MODE_ON, 0) == 1)
            .put("screen_interactive", pm.isInteractive)
            .put("battery_temp_c_start", batteryTempC(ctx)).put("thermal_status_start", pm.currentThermalStatus)
        val configs = JSONArray()
        var pssLoaded = 0.0
        for (threads in listOf(2, 4)) {
            val h = EdgeLmNative.loadModel(model.absolutePath, 512, threads)
            assertTrue("model failed to load", h != 0L)
            val prompts = listOf("short" to shortPrompt, "long_128" to promptOf(h, 128))
            for ((name, prompt) in prompts) {
                val pre = ArrayList<Double>()
                val dec = ArrayList<Double>()
                var nPrompt = 0
                repeat(nWarmup + nRuns) { r ->
                    val n = EdgeLmNative.generate(h, prompt, newTokens, 0f, 0, 1f, 0, true, true) { true }
                    assertEquals(newTokens, n)
                    val s = GenStats.parse(EdgeLmNative.lastStatsJson(h))
                    nPrompt = s.nPrompt
                    if (r >= nWarmup) {
                        pre += s.nPrompt / (s.promptMs / 1000.0)
                        dec += s.nGen / (s.genMs / 1000.0)
                    }
                }
                configs.put(JSONObject().put("threads", threads).put("prompt", name)
                    .put("n_prompt_tokens", nPrompt).put("n_new_tokens", newTokens)
                    .put("prefill_tok_s", stats(pre)).put("decode_tok_s", stats(dec)))
            }
            pssLoaded = maxOf(pssLoaded, pssMb())
            EdgeLmNative.freeModel(h)
        }
        conditions.put("battery_temp_c_end", batteryTempC(ctx)).put("thermal_status_end", pm.currentThermalStatus)
        val out = JSONObject()
            .put("protocol", "roadmap Phase 10 step 9: release, airplane mode, screen on; 1 warm-up + 5 runs; " +
                "greedy, 256 new tokens (EOS ignored); 2 and 4 threads; short and 128-token prompts")
            .put("n_warmup", nWarmup).put("n_runs", nRuns)
            .put("build_type", BuildConfig.BUILD_TYPE)
            .put("model_file", BuildConfig.MODEL_FILE).put("model_sha256", BuildConfig.MODEL_SHA256)
            .put("pss_mb", JSONObject().put("before_load", pssBefore).put("model_loaded_max", pssLoaded)
                .put("source", "Debug.getMemoryInfo totalPss of the app process (instrumentation runs in it)"))
            .put("device", JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                .put("soc", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else JSONObject.NULL)
                .put("android", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT)
                .put("abi", Build.SUPPORTED_ABIS.first()))
            .put("conditions", conditions)
            .put("configs", configs)
        File(ctx.getExternalFilesDir(null), "profile.json").writeText(out.toString(2) + "\n")
    }
}
