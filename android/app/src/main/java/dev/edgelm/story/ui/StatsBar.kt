package dev.edgelm.story.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import dev.edgelm.story.GenStats

@Composable
fun StatsBar(stats: GenStats?) {
    if (stats == null) return
    Text(
        "prefill %.0f tok/s (%.0f ms) | decode %.1f tok/s | %d tokens".format(
            stats.prefillTokPerSec, stats.promptMs, stats.decodeTokPerSec, stats.nGen,
        ),
        style = MaterialTheme.typography.labelMedium,
    )
}
