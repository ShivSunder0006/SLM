package dev.edgelm.story

import android.content.Context
import java.io.File
import java.io.InputStream
import java.security.MessageDigest

/** Copies a bundled asset to filesDir once and verifies its SHA-256 (roadmap Phase 10 step 5). */
object ModelInstaller {
    fun install(context: Context, assetName: String, expectedSha256: String, onProgress: (Float) -> Unit): File {
        require(expectedSha256.length == 64) { "no SHA-256 for $assetName: run scripts/stage_android_model.ps1" }
        val dest = File(context.filesDir, assetName)
        if (dest.isFile && sha256(dest.inputStream()) == expectedSha256) {
            onProgress(1f)
            return dest
        }
        val total = context.assets.openFd(assetName).use { it.length }.coerceAtLeast(1)
        val tmp = File(context.filesDir, "$assetName.tmp")
        val md = MessageDigest.getInstance("SHA-256")
        context.assets.open(assetName).use { input ->
            tmp.outputStream().use { out ->
                val buf = ByteArray(1 shl 20)
                var copied = 0L
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    out.write(buf, 0, n)
                    md.update(buf, 0, n)
                    copied += n
                    onProgress((copied.toFloat() / total).coerceAtMost(1f))
                }
            }
        }
        val got = md.digest().toHex()
        if (got != expectedSha256) {
            tmp.delete()
            error("SHA-256 mismatch for $assetName: got $got")
        }
        check(tmp.renameTo(dest)) { "could not move $assetName into place" }
        return dest
    }

    /** SHA-256 of a bundled asset read in place (used for the small game pool). */
    fun assetSha256(context: Context, assetName: String): String =
        context.assets.open(assetName).use { sha256(it) }

    fun sha256(input: InputStream): String = input.use {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(1 shl 20)
        while (true) {
            val n = it.read(buf)
            if (n < 0) break
            md.update(buf, 0, n)
        }
        md.digest().toHex()
    }

    private fun ByteArray.toHex() = joinToString("") { "%02x".format(it) }
}
