package dev.edgelm.story.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.edgelm.story.GenerationParams
import dev.edgelm.story.StoryViewModel

private val SAMPLES = listOf(
    "Once upon a time, a small turtle named Pip wanted to see the top of the hill.",
    "Mia found a shiny blue key under her bed one morning.",
    "The old dog Rusty did not like the rain.",
    "Tom and his sister built a fort out of blankets.",
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun StoryScreen(vm: StoryViewModel) {
    val st by vm.state.collectAsState()
    var settings by remember { mutableStateOf(false) }
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("EdgeLM Story", style = MaterialTheme.typography.headlineSmall)
        Text("On-device story continuation (not a chat).", style = MaterialTheme.typography.bodySmall)
        OutlinedTextField(st.prompt, vm::setPrompt, Modifier.fillMaxWidth(), label = { Text("Start a story") },
                          enabled = !st.isGenerating)
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SAMPLES.forEach { s -> AssistChip(onClick = { vm.setPrompt(s) }, label = { Text(s.take(28) + "…") }) }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            if (st.isGenerating) Button(onClick = vm::stop) { Text("Stop") }
            else Button(onClick = vm::generate, enabled = st.prompt.isNotBlank()) { Text("Generate") }
            OutlinedButton(onClick = { settings = true }) { Text("Settings") }
        }
        StatsBar(st.stats)
        st.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        Text(st.text, Modifier.fillMaxWidth().weight(1f, fill = false).verticalScroll(rememberScrollState()))
    }
    if (settings) {
        ModalBottomSheet(onDismissRequest = { settings = false }) {
            Settings(st.params, vm::setParams)
        }
    }
}

@Composable
private fun Settings(p: GenerationParams, set: (GenerationParams) -> Unit) {
    Column(Modifier.padding(16.dp)) {
        Text("Temperature %.2f".format(p.temperature))
        Slider(p.temperature, { set(p.copy(temperature = it)) }, valueRange = 0.1f..1.5f)
        Text("Top-k ${p.topK}")
        Slider(p.topK.toFloat(), { set(p.copy(topK = it.toInt())) }, valueRange = 1f..100f)
        Text("Top-p %.2f".format(p.topP))
        Slider(p.topP, { set(p.copy(topP = it)) }, valueRange = 0.5f..1f)
        Text("Max tokens ${p.maxTokens}")
        Slider(p.maxTokens.toFloat(), { set(p.copy(maxTokens = it.toInt())) }, valueRange = 16f..480f)
        Text("Seed ${p.seed}")
        Slider(p.seed.toFloat(), { set(p.copy(seed = it.toInt())) }, valueRange = 0f..1000f)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Greedy")
            Switch(p.greedy, { set(p.copy(greedy = it)) }, Modifier.padding(start = 8.dp))
        }
        Text("Threads are fixed at ${p.threads} when the model loads.", style = MaterialTheme.typography.bodySmall)
    }
}
