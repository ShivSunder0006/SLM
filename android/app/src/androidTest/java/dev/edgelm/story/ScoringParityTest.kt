package dev.edgelm.story

import android.os.Build
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * P10-AC8 (ADR-026), phone side: scores every context in parity_contexts.jsonl with the app's
 * own engine (the scorePair call the game uses) and writes phone_scores.jsonl plus a meta file
 * next to it. The comparison with the desktop Q8_0 runs on the desktop:
 * scripts/android_score_parity.py. Skipped when the contexts file was not pushed.
 */
@RunWith(AndroidJUnit4::class)
class ScoringParityTest {
    @Test
    fun scorePoolContexts() = runBlocking {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = ctx.getExternalFilesDir(null)!!
        val input = File(dir, "parity_contexts.jsonl")
        assumeTrue("push parity_contexts.jsonl to $dir first", input.exists())

        val engine = LlamaEngine(ctx)
        val t0 = System.nanoTime()
        engine.ensureLoaded {}.getOrThrow()
        val loadMs = (System.nanoTime() - t0) / 1e6

        val out = File(dir, "phone_scores.jsonl.tmp")
        var n = 0
        var nan = 0
        val ms = ArrayList<Double>()
        out.bufferedWriter().use { w ->
            for (line in input.readLines()) {
                if (line.isBlank()) continue
                val r = JSONObject(line)
                val s0 = System.nanoTime()
                val s = engine.score(r.getString("context"), r.getString("a"), r.getString("b"))
                ms += (System.nanoTime() - s0) / 1e6
                if (s.isNaN()) { nan++; r.put("score", JSONObject.NULL) } else r.put("score", s)
                w.write(r.toString()); w.write("\n")
                n++
            }
        }
        engine.close()
        out.renameTo(File(dir, "phone_scores.jsonl"))

        ms.sort()
        val meta = JSONObject()
            .put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
            .put("soc", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else JSONObject.NULL)
            .put("android", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT)
            .put("abi", Build.SUPPORTED_ABIS.first())
            .put("app_version", BuildConfig.VERSION_NAME).put("build_type", BuildConfig.BUILD_TYPE)
            .put("model_file", BuildConfig.MODEL_FILE).put("model_sha256", BuildConfig.MODEL_SHA256)
            .put("threads", 4).put("n_ctx", 512)
            .put("n_scored", n).put("n_nan", nan)
            .put("model_load_ms", loadMs)
            .put("score_ms_median", ms[ms.size / 2]).put("score_ms_max", ms.last())
            .put("note", "score_ms is one scorePair call (prefill of the whole context) in the instrumented test, not the P10-AC10 latency protocol")
        File(dir, "phone_scores.meta.json").writeText(meta.toString(2) + "\n")
        assertTrue("$nan of $n contexts could not be scored", nan == 0)
    }
}
