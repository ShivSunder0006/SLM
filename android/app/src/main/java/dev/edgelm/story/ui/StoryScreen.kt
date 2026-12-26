package dev.edgelm.story.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.collectIsDraggedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AssistChip
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.edgelm.story.Ending
import dev.edgelm.story.GenerationParams
import dev.edgelm.story.StoryUiState
import dev.edgelm.story.StoryViewModel
import kotlinx.coroutines.launch

private val SAMPLES = listOf(
    "Pip the turtle" to "Once upon a time, a small turtle named Pip wanted to see the top of the hill.",
    "The blue key" to "Mia found a shiny blue key under her bed one morning.",
    "Rusty and the rain" to "The old dog Rusty did not like the rain.",
    "The blanket fort" to "Tom and his sister built a fort out of blankets.",
)

/** Reading pace of the page, in characters a second. The model is usually far quicker (see Speed). */
private const val PACE = 90f

private val PAGE = RoundedCornerShape(topStart = 8.dp, bottomStart = 8.dp, topEnd = 22.dp, bottomEnd = 22.dp)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun StoryScreen(vm: StoryViewModel, onHome: () -> Unit) {
    val st by vm.state.collectAsState()
    var settings by rememberSaveable { mutableStateOf(false) }
    val progress = st.installProgress
    if (progress != null) return Unpacking(progress)
    LightBarIcons()
    val reveal = rememberReveal(st)
    val large = LocalDensity.current.fontScale > 1.4f
    val typing = WindowInsets.ime.getBottom(LocalDensity.current) > 0
    val head = @Composable { note: Boolean ->
        LinkButton("Home", onHome, color = Color.White)
        Text("Tell me a story", Modifier.padding(horizontal = 16.dp).semantics { heading() },
             color = Color.White, style = MaterialTheme.typography.headlineLarge)
        if (note) Text(NOTE, Modifier.padding(horizontal = 16.dp).padding(bottom = 10.dp),
                       color = Color.White, style = MaterialTheme.typography.bodyMedium)
    }
    BoxWithConstraints(Modifier.fillMaxSize().background(Storybook.Night)) {
        val top = Modifier.windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top))
        if (maxWidth > 600.dp) {
            Row(Modifier.windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Start))) {
                Page(st, reveal, note = true, Modifier.weight(1f).fillMaxHeight().then(top)
                    .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom))
                    .padding(vertical = 12.dp))
                Column(Modifier.weight(1f).fillMaxHeight()) {
                    Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).then(top)) { head(false) }
                    Desk(st, vm, reveal, large) { settings = true }
                }
            }
        } else {
            Column {
                Column(top) { head(!large) }
                // Only a sliver of page is left above the keyboard, so it is hidden while typing.
                Page(st, reveal, note = large, Modifier.weight(1f).fillMaxWidth().padding(bottom = 14.dp)
                    .alpha(if (typing) 0f else 1f))
                Desk(st, vm, reveal, large) { settings = true }
            }
        }
    }
    if (settings) {
        // Opened in full: from full height, the first Back would only half close it.
        val sheet = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ModalBottomSheet({ settings = false }, sheetState = sheet, containerColor = Storybook.Paper) {
            Settings(st.params, vm::setParams)
        }
    }
}

private const val NOTE = "You write the first line, the phone continues it. It is not a chat."

/** Uncovers the story at [PACE], however fast it was written. */
private class Reveal(length: Int) {
    val shown = Animatable(length.toFloat())
    var length by mutableIntStateOf(length)

    /** The page scrolls along with a new story until the reader drags it. */
    var follow by mutableStateOf(false)
    val done by derivedStateOf { shown.value >= this.length }

    suspend fun showAll() = shown.snapTo(length.toFloat())
}

/** A story that is already there (after a rotation, or coming back) is shown whole. */
@Composable
private fun rememberReveal(st: StoryUiState): Reveal {
    val r = remember { Reveal(st.text.length) }
    LaunchedEffect(st.isGenerating) { if (st.isGenerating) r.follow = true }
    LaunchedEffect(st.text.length) {
        val end = st.text.length
        r.length = end
        if (end < r.shown.value) {
            r.shown.snapTo(st.opening.length.toFloat())
        }
        val left = end - r.shown.value
        r.shown.animateTo(end.toFloat(), tween((left / PACE * 1000).toInt(), easing = LinearEasing))
    }
    return r
}

/** The book page. New words fade in, and the page follows them unless the reader scrolls away. */
@Composable
private fun Page(st: StoryUiState, reveal: Reveal, note: Boolean, modifier: Modifier) {
    val scroll = rememberScrollState()
    val dragged by scroll.interactionSource.collectIsDraggedAsState()
    LaunchedEffect(dragged) { if (dragged) reveal.follow = false }
    val told = reveal.done && !st.isGenerating
    LaunchedEffect(told, scroll.maxValue) { if (told && reveal.follow) scroll.animateScrollTo(scroll.maxValue) }
    Column(
        modifier.padding(start = 14.dp, end = 20.dp)
            .background(Storybook.PageEdge, PAGE).padding(end = 6.dp, bottom = 6.dp)
            .clip(PAGE).background(Storybook.Paper).verticalScroll(scroll).padding(24.dp, 20.dp),
        Arrangement.spacedBy(12.dp),
    ) {
        if (st.text.isEmpty()) {
            Frog(Modifier.width(72.dp).align(Alignment.CenterHorizontally))
            Text("This page is empty. Write a first line below, or pick one.", Modifier.fillMaxWidth(),
                 style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
            if (note) Text(NOTE, Modifier.fillMaxWidth(), style = MaterialTheme.typography.bodyMedium,
                           textAlign = TextAlign.Center)
        } else {
            StoryText(st, reveal, scroll)
        }
        val end = if (!told) null else when (st.ending) {
            Ending.TheEnd -> "The end"
            Ending.OutOfRoom -> "That is all that fits. The story length is in Settings."
            null -> null
        }
        end?.let {
            Text(it, Modifier.fillMaxWidth(), style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
        }
        st.error?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyLarge) }
    }
}

/**
 * The words are laid out at once and uncovered by a page-coloured veil, which is redrawn without
 * laying the text out again: the CPU is busy with the model while this runs.
 */
@Composable
private fun StoryText(st: StoryUiState, reveal: Reveal, scroll: ScrollState) {
    var layout by remember { mutableStateOf<TextLayoutResult?>(null) }
    val below = with(LocalDensity.current) { 56.dp.toPx() }
    LaunchedEffect(scroll) {
        // How far down the page the last uncovered word is, sliding smoothly from line to line.
        snapshotFlow {
            val l = layout
            val at = reveal.shown.value.toInt()
            if (l == null || reveal.done || at >= l.layoutInput.text.length) return@snapshotFlow null
            val line = l.getLineForOffset(at)
            val along = l.getHorizontalPosition(at, usePrimaryDirection = true) / l.size.width.coerceAtLeast(1)
            l.getLineTop(line) + along * (l.getLineBottom(line) - l.getLineTop(line))
        }.collect { y ->
            if (y != null && reveal.follow) scroll.scrollTo((y + below * 1.5f - scroll.viewportSize).toInt().coerceAtLeast(0))
        }
    }
    val body = remember(st.text, st.opening) {
        buildAnnotatedString {
            withStyle(SpanStyle(fontWeight = FontWeight.ExtraBold)) { append(st.opening) }
            append(st.text.removePrefix(st.opening))
        }
    }
    Text(
        body,
        Modifier.fillMaxWidth().drawWithContent {
            drawContent()
            val l = layout ?: return@drawWithContent
            val at = reveal.shown.value.toInt()
            if (reveal.done || at >= l.layoutInput.text.length) return@drawWithContent
            val line = l.getLineForOffset(at)
            val x = l.getHorizontalPosition(at, usePrimaryDirection = true)
            val y = l.getLineTop(line)
            val bottom = l.getLineBottom(line)
            val veil = Brush.horizontalGradient(
                listOf(Storybook.Paper.copy(alpha = 0f), Storybook.Paper), startX = x - 48.dp.toPx(), endX = x,
            )
            drawRect(veil, Offset(x - 48.dp.toPx(), y), Size(size.width - x + 48.dp.toPx(), bottom - y))
            drawRect(Storybook.Paper, Offset(0f, bottom), Size(size.width, size.height - bottom))
        },
        style = MaterialTheme.typography.bodyLarge.copy(fontSize = 18.sp, lineHeight = 28.sp),
        onTextLayout = { layout = it },
    )
}

/** Where the first line is written, pinned above the keyboard. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Desk(st: StoryUiState, vm: StoryViewModel, reveal: Reveal, large: Boolean, onSettings: () -> Unit) {
    val scope = rememberCoroutineScope()
    val focus = LocalFocusManager.current
    var nerd by rememberSaveable { mutableStateOf(false) }
    Column(
        Modifier.fillMaxWidth()
            .background(Storybook.Paper, RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
            .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom + WindowInsetsSides.End))
            .padding(vertical = 12.dp),
        Arrangement.spacedBy(6.dp),
    ) {
        // With very large text, the page needs this room once there is a story on it.
        if (!large || st.text.isEmpty()) Row(
            Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            Arrangement.spacedBy(8.dp),
        ) {
            for ((name, line) in SAMPLES) {
                AssistChip({ vm.setPrompt(line) }, { Text(name) }, enabled = !st.isGenerating)
            }
        }
        OutlinedTextField(
            st.prompt, vm::setPrompt,
            Modifier.fillMaxWidth().padding(horizontal = 16.dp).semantics { contentDescription = "First line of the story" },
            placeholder = { Text("Once upon a time…") }, enabled = !st.isGenerating, maxLines = if (large) 2 else 3,
            shape = RoundedCornerShape(16.dp),
            keyboardOptions = KeyboardOptions(KeyboardCapitalization.Sentences),
        )
        FlowRow(
            Modifier.padding(horizontal = 16.dp), Arrangement.spacedBy(4.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
        ) {
            if (st.isGenerating) ChunkyButton("Stop", vm::stop, style = ChunkyStyle.Fox)
            else if (!reveal.done) ChunkyButton("Show it all", { scope.launch { reveal.showAll() } })
            else ChunkyButton("Tell it", { focus.clearFocus(); vm.generate() }, style = ChunkyStyle.Sunny,
                              enabled = st.prompt.isNotBlank())
            LinkButton("Settings", onSettings)
            LinkButton(if (nerd) "Hide speed" else "Speed", { nerd = !nerd })
        }
        if (nerd) {
            Column(Modifier.padding(horizontal = 16.dp)) {
                if (st.stats == null) Text("Tell a story to measure this phone's speed.",
                                           style = MaterialTheme.typography.labelMedium)
                else StatsBar(st.stats)
            }
        }
    }
}

@Composable
private fun Settings(p: GenerationParams, set: (GenerationParams) -> Unit) {
    Column(
        Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 22.dp).padding(bottom = 24.dp),
        Arrangement.spacedBy(6.dp),
    ) {
        Text("Story settings", Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineMedium)
        Setting("Story length", "up to ${p.maxTokens} tokens (a token is a word or part of one)",
                p.maxTokens.toFloat(), 16f..480f) { set(p.copy(maxTokens = it.toInt())) }
        Row(
            Modifier.fillMaxWidth().heightIn(min = 48.dp)
                .toggleable(p.greedy, role = Role.Switch) { set(p.copy(greedy = it)) },
            Arrangement.spacedBy(12.dp), Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text("No surprises", style = MaterialTheme.typography.titleMedium)
                Text("Always the likeliest next word (greedy). The settings below then do nothing.",
                     style = MaterialTheme.typography.bodyMedium)
            }
            Switch(p.greedy, null)
        }
        val on = !p.greedy
        Setting("Surprise", "temperature %.2f".format(p.temperature), p.temperature, 0.1f..1.5f, on) {
            set(p.copy(temperature = it))
        }
        Setting("Word choice", "from the ${p.topK} likeliest (top-k)", p.topK.toFloat(), 1f..100f, on) {
            set(p.copy(topK = it.toInt()))
        }
        Setting("Skip unlikely words", "keep the likeliest %.0f%% (top-p)".format(p.topP * 100), p.topP, 0.5f..1f, on) {
            set(p.copy(topP = it))
        }
        Setting("Story number", "${p.seed} (seed): change it for a different story from the same line",
                p.seed.toFloat(), 0f..1000f, on) { set(p.copy(seed = it.toInt())) }
        LinkButton("Back to the usual settings", { set(GenerationParams()) })
        Text("Uses ${p.threads} processor threads, fixed when the model loads.", style = MaterialTheme.typography.bodySmall)
    }
}

@Composable
private fun Setting(
    name: String, value: String, at: Float, range: ClosedFloatingPointRange<Float>, enabled: Boolean = true,
    set: (Float) -> Unit,
) {
    Column {
        Text(name, style = MaterialTheme.typography.titleMedium)
        Text(value, style = MaterialTheme.typography.bodyMedium)
        Slider(at, set, Modifier.semantics { contentDescription = "$name, $value" }, enabled, range)
    }
}
