package dev.edgelm.story.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import dev.edgelm.story.Sounds

/** First screen: the title, the tug scene and one large button per mode. */
@Composable
fun HomeScreen(onPlay: () -> Unit, onStory: () -> Unit, sounds: Sounds) {
    // Sky above and grass below, so both colours run behind the system bars.
    val ground = Brush.verticalGradient(0.5f to Storybook.Sky, 0.5f to Storybook.Grass)
    BoxWithConstraints(Modifier.fillMaxSize().background(ground)) {
        if (maxWidth > maxHeight) {
            Row(Modifier.background(Storybook.Grass)) {
                Column(
                    Modifier.weight(1f).fillMaxHeight().background(Storybook.Sky),
                    verticalArrangement = Arrangement.SpaceBetween,
                ) {
                    Title(Modifier.weight(1f).fillMaxWidth(), size = 34f)
                    TugScene(Modifier.fillMaxWidth(), driftingClouds = true)
                }
                Column(
                    Modifier.weight(1f).fillMaxHeight().safeDrawingPadding().verticalScroll(rememberScrollState()),
                ) {
                    SoundSwitch(sounds, Modifier.align(Alignment.End))
                    Choices(onPlay, onStory, Modifier)
                }
            }
        } else {
            val screen = maxHeight
            Column(
                Modifier.verticalScroll(rememberScrollState()).heightIn(min = screen).background(Storybook.Sky),
                verticalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(Modifier.statusBarsPadding()) {
                    SoundSwitch(sounds, Modifier.align(Alignment.End))
                    Title(Modifier.fillMaxWidth().padding(vertical = 20.dp), size = 64f)
                }
                Column(Modifier.fillMaxWidth()) {
                    TugScene(Modifier.fillMaxWidth(), driftingClouds = true)
                    Box(Modifier.fillMaxWidth().background(Storybook.Grass), Alignment.TopCenter) {
                        Choices(onPlay, onStory, Modifier.padding(bottom = 72.dp))
                    }
                }
            }
        }
    }
}

@Composable
private fun SoundSwitch(sounds: Sounds, modifier: Modifier) =
    LinkButton(if (sounds.on) "Sound is on" else "Sound is off", sounds::toggle, modifier)

@Composable
private fun Choices(onPlay: () -> Unit, onStory: () -> Unit, modifier: Modifier) {
    Column(
        modifier.widthIn(max = 480.dp).padding(horizontal = 24.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp),
    ) {
        ChunkyButton("Play Tug of Words", onPlay, Modifier.fillMaxWidth(),
                     detail = "Two teams, one phone. Pull with clues.")
        ChunkyButton("Tell me a story", onStory, Modifier.fillMaxWidth(),
                     detail = "You start it, the phone carries on.", style = ChunkyStyle.Sunny)
    }
}

/** Paper-white lettering with an ink outline: the outline is a second copy drawn as a stroke. */
@Composable
private fun Title(modifier: Modifier, size: Float) {
    val outline = with(LocalDensity.current) { 8.dp.toPx() }
    val style = MaterialTheme.typography.displayLarge.copy(
        fontSize = size.sp, lineHeight = 0.9.em, textAlign = TextAlign.Center,
    )
    val text = if (size > 50f) "Tug of\nWords" else "Tug of Words"
    Box(modifier, Alignment.Center) {
        val stroked = style.copy(color = Storybook.Ink, drawStyle = Stroke(outline, join = StrokeJoin.Round))
        Text(text, Modifier.offset(y = 3.dp).clearAndSetSemantics {}, style = stroked)
        Text(text, Modifier.clearAndSetSemantics {}, style = stroked)
        Text(text, Modifier.semantics { heading() }, style = style.copy(color = Storybook.Paper))
    }
}
