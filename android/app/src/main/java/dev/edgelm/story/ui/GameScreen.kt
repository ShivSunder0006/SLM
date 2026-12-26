package dev.edgelm.story.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import dev.edgelm.story.GameRules
import dev.edgelm.story.GameViewModel
import dev.edgelm.story.Team
import kotlin.math.abs

private val TEAM_A = Color(0xFF4FC3F7)
private val TEAM_B = Color(0xFFFFB74D)
private const val BAR_RANGE = 6.0 // nats shown from centre to either end

@Composable
fun GameScreen(vm: GameViewModel) {
    val st by vm.state.collectAsState()
    var showHelp by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { if (vm.state.value.frame == null) vm.newRound() }
    val f = st.frame
    if (f == null) return
    // Scrolling content on top, the clue input pinned below it: the root applies safeDrawingPadding
    // (keyboard included), so the field and Pull! stay visible above the keyboard.
    Column(Modifier.fillMaxSize().padding(16.dp)) {
    Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Finish the sentence:", style = MaterialTheme.typography.labelLarge)
        Text("${f.frame} …", style = MaterialTheme.typography.headlineSmall)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Team A: ${f.a}", color = TEAM_A, style = MaterialTheme.typography.titleMedium)
            Text("Team B: ${f.b}", color = TEAM_B, style = MaterialTheme.typography.titleMedium)
        }
        Rope(st.relative)
        Text(
            when {
                st.clues.isEmpty() -> "Even start. Write clues that make your word the natural next word."
                GameRules.tooClose(st.relative) -> "Too close to call (%.2f)".format(st.relative)
                st.relative > 0 -> "Pulling toward ${f.a} (%+.2f)".format(st.relative)
                else -> "Pulling toward ${f.b} (%+.2f)".format(st.relative)
            },
            style = MaterialTheme.typography.bodyMedium,
        )
        st.clues.forEachIndexed { i, c ->
            Text("${i + 1}. Team ${c.team}: ${c.text}  (%+.2f)".format(c.score),
                 color = if (c.team == Team.A) TEAM_A else TEAM_B)
        }
        if (st.isOver) {
            val w = st.winner
            Text(
                if (w == null) "Draw!" else "Team $w wins with \"${if (w == Team.A) f.a else f.b}\"!" +
                    if (GameRules.tooClose(st.relative)) " (a close one)" else "",
                style = MaterialTheme.typography.headlineSmall,
            )
            Button(onClick = vm::newRound) { Text("New round") }
        }
        st.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        TextButton(onClick = { showHelp = !showHelp }) { Text(if (showHelp) "Hide how it works" else "How it works") }
        if (showHelp) HowItWorks()
        Spacer(Modifier.height(24.dp))
    }
    if (!st.isOver) {
        Column(Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            st.rejection?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = st.draft, onValueChange = vm::setDraft, modifier = Modifier.weight(1f),
                    label = { Text("Team ${st.nextTeam}: clue ${st.clues.size / 2 + 1} of ${GameRules.TURNS_PER_TEAM}") },
                    enabled = !st.isScoring && st.baseline != null,
                )
                Spacer(Modifier.width(8.dp))
                if (st.isScoring) CircularProgressIndicator()
                else Button(onClick = vm::submit, enabled = st.baseline != null) { Text("Pull!") }
            }
        }
    }
    }
}

@Composable
private fun Rope(relative: Double) {
    val zone = GameRules.CLOSE_ZONE / BAR_RANGE
    Canvas(Modifier.fillMaxWidth().height(36.dp)) {
        val mid = size.width / 2
        val half = size.width / 2
        drawRect(Color(0xFF263238), size = size)
        drawRect(Color(0xFF37474F), topLeft = Offset(mid - (zone * half).toFloat(), 0f),
                 size = Size((2 * zone * half).toFloat(), size.height))
        val r = size.height * 0.35f
        val x = (relative.coerceIn(-BAR_RANGE, BAR_RANGE) / BAR_RANGE * (half - r)).toFloat()
        // Team A pulls left (toward its side), team B right.
        val pos = mid - x
        drawRect(if (x >= 0) TEAM_A else TEAM_B, topLeft = Offset(minOf(mid, pos), size.height * 0.3f),
                 size = Size(abs(x), size.height * 0.4f))
        drawCircle(Color.White, radius = r, center = Offset(pos, size.height / 2))
    }
}

@Composable
private fun HowItWorks() {
    Text(
        "The model reads all clues so far, then the sentence, and compares how likely each team's " +
            "word is as the next word. The bar shows how far the clues moved it from the start.\n\n" +
            "It mostly follows which words go together in children's stories. Word order and " +
            "\"not X\" clues usually do not work: in our tests it read negation inside a sentence " +
            "close to chance.\n\nSmall moves are noise: even neutral sentences shift the odds by " +
            "more than 2:1 about half the time, so the grey middle zone means too close to call. " +
            "You may not use either team's word, or a word that starts or ends with it.",
        style = MaterialTheme.typography.bodySmall,
    )
}
