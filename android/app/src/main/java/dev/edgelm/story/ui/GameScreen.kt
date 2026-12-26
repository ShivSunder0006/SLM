package dev.edgelm.story.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.keyframes
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.LineBreak
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import dev.edgelm.story.Clue
import dev.edgelm.story.Cue
import dev.edgelm.story.Frame
import dev.edgelm.story.GameRules
import dev.edgelm.story.GameUiState
import dev.edgelm.story.GameViewModel
import dev.edgelm.story.Referee
import dev.edgelm.story.Sounds
import dev.edgelm.story.Team
import dev.edgelm.story.label
import dev.edgelm.story.word
import kotlinx.coroutines.delay
import kotlin.math.abs

/** Time to watch the rope settle before the pass card or the result covers it. */
private const val SETTLE_MS = 1700L

private val Team.color get() = if (this == Team.A) Storybook.Bear else Storybook.Fox
private val Team.button get() = if (this == Team.A) ChunkyStyle.Bear else ChunkyStyle.Fox

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GameScreen(vm: GameViewModel, sounds: Sounds, onHome: () -> Unit) {
    val st by vm.state.collectAsState()
    var help by rememberSaveable { mutableStateOf(false) }
    var settled by remember { mutableIntStateOf(vm.state.value.clues.size) }
    LaunchedEffect(Unit) { if (vm.state.value.frame == null) vm.newRound() }
    // Vibration needs no permission this way, and follows the phone's own touch-feedback setting.
    val haptics = LocalHapticFeedback.current
    val cue = { c: Cue ->
        haptics.performHapticFeedback(if (c == Cue.Rejected) HapticFeedbackType.Reject else HapticFeedbackType.Confirm)
        sounds.play(c)
    }
    LaunchedEffect(vm) {
        var old = vm.state.value
        vm.state.collect { new ->
            Cue.between(old, new)?.let(cue)
            old = new
        }
    }
    LaunchedEffect(st.clues.size) {
        if (st.clues.size > settled) delay(SETTLE_MS)
        settled = st.clues.size
    }
    val f = st.frame ?: return
    val rested = settled == st.clues.size
    val progress = st.installProgress
    when {
        progress != null -> Unpacking(progress)
        st.isOver && rested -> Result(st, vm::newRound, onHome) { cue(Cue.Win) }
        st.handover && rested -> PassCard(st.nextTeam, vm::ready)
        else -> Round(st, f, canType = rested && !st.handover && !st.isOver, vm, onHome) { help = true }
    }
    if (help) {
        ModalBottomSheet(onDismissRequest = { help = false }, containerColor = Storybook.Paper) { HowItWorks() }
    }
}

@Composable
private fun Round(
    st: GameUiState, f: Frame, canType: Boolean, vm: GameViewModel, onHome: () -> Unit, onHelp: () -> Unit,
) {
    val scene = @Composable { TugScene(Modifier.fillMaxWidth(), st.relative, pulling = st.isScoring && st.baseline != null) }
    val top = @Composable {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            LinkButton("Home", onHome)
            LinkButton("How it works", onHelp)
        }
        Column(Modifier.padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Sentence(f)
            Words(f)
        }
    }
    val below = @Composable {
        Says(Referee.line(st))
        if (st.error != null && st.baseline == null) {
            ChunkyButton("Try again", vm::newRound, Modifier.padding(16.dp), style = ChunkyStyle.Sunny)
        }
        Clues(st.clues.takeLast(2))
    }
    BoxWithConstraints(Modifier.fillMaxSize().background(Storybook.Grass)) {
        // Decided by width alone, so opening the keyboard never swaps the layout.
        if (maxWidth > 600.dp) {
            Row {
                Column(
                    Modifier.weight(1f).fillMaxHeight().verticalScroll(rememberScrollState()),
                ) {
                    Spacer(Modifier.fillMaxWidth().height(24.dp).background(Storybook.Sky))
                    scene()
                    below()
                }
                Column(Modifier.weight(1f).fillMaxHeight().background(Storybook.Sky)) {
                    Column(
                        Modifier.weight(1f).verticalScroll(rememberScrollState()).windowInsetsPadding(
                            WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.End),
                        ),
                    ) { top() }
                    ClueForm(st, canType, vm)
                }
            }
        } else {
            Column {
                Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
                    Column(
                        Modifier.fillMaxWidth().background(Storybook.Sky)
                            .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top)),
                    ) { top() }
                    scene()
                    below()
                }
                ClueForm(st, canType, vm)
            }
        }
    }
}

@Composable
fun LinkButton(
    label: String, onClick: () -> Unit, modifier: Modifier = Modifier, color: Color = Storybook.Ink,
) = TextButton(onClick, modifier) {
    Text(label, color = color, style = MaterialTheme.typography.titleMedium)
}

@Composable
private fun Sentence(f: Frame) {
    Text(
        "${f.frame}\u00A0____", // no-break space: the blank stays with the last word
        Modifier.fillMaxWidth().background(Storybook.Paper, RoundedCornerShape(16.dp)).padding(14.dp)
            .semantics { heading(); contentDescription = "Finish the sentence: ${f.frame}, blank" },
        style = MaterialTheme.typography.headlineSmall.copy(lineBreak = LineBreak.Heading),
        textAlign = TextAlign.Center,
    )
}

/** Each team's word; the cards flip in at the start of a round. */
@Composable
private fun Words(f: Frame) {
    val turn = remember(f.id) { Animatable(90f) }
    LaunchedEffect(f.id) { turn.animateTo(0f, tween(450)) }
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        for (team in Team.entries) {
            Column(
                Modifier.weight(1f).graphicsLayer { rotationX = turn.value }
                    .background(team.color, RoundedCornerShape(16.dp)).padding(8.dp)
                    .semantics(mergeDescendants = true) {},
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text("${team.label} want", color = Color.White, style = MaterialTheme.typography.labelLarge)
                Text(f.word(team), color = Color.White, style = MaterialTheme.typography.headlineSmall)
            }
        }
    }
}

@Composable
private fun Says(line: String) {
    Row(Modifier.padding(16.dp, 10.dp), Arrangement.spacedBy(10.dp), Alignment.CenterVertically) {
        Frog(Modifier.width(56.dp))
        Text(
            line,
            Modifier.weight(1f).background(Storybook.Paper, RoundedCornerShape(16.dp)).padding(14.dp, 10.dp)
                .semantics { liveRegion = LiveRegionMode.Polite },
            style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
private fun Clues(clues: List<Clue>) {
    Column(Modifier.padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        for (c in clues) {
            Text(
                buildAnnotatedString {
                    withStyle(SpanStyle(c.team.color, fontWeight = FontWeight.ExtraBold)) { append("${c.team.label}: ") }
                    append(c.text)
                },
                Modifier.fillMaxWidth().background(Storybook.Paper, RoundedCornerShape(12.dp)).padding(12.dp, 6.dp),
                style = MaterialTheme.typography.bodyMedium,
            )
        }
        Spacer(Modifier.height(6.dp))
    }
}

/** Pinned under the scrolling part, above the keyboard. A rejected clue shakes the field. */
@Composable
private fun ClueForm(st: GameUiState, canType: Boolean, vm: GameViewModel) {
    // While the last pull settles, keep showing the team that made it.
    val team = if (canType || st.clues.isEmpty()) st.nextTeam else st.clues.last().team
    val turn = if (canType || st.clues.isEmpty()) st.clues.size / 2 + 1 else (st.clues.size + 1) / 2
    val enabled = canType && !st.isScoring && st.baseline != null
    val label = "${team.label}, clue $turn of ${GameRules.TURNS_PER_TEAM}"
    val focus = LocalFocusManager.current
    val shake = remember { Animatable(0f) }
    LaunchedEffect(st.rejection) {
        if (st.rejection != null) shake.animateTo(0f, keyframes { durationMillis = 300; -7f at 75; 7f at 150; -4f at 225 })
    }
    val pull = {
        vm.submit()
        // An accepted clue closes the keyboard, so the rope is in view while it moves.
        if (vm.state.value.isScoring) focus.clearFocus()
    }
    Column(
        Modifier.fillMaxWidth()
            .background(Storybook.Paper, RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
            .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom + WindowInsetsSides.End))
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(label, color = team.color, style = MaterialTheme.typography.titleMedium)
        st.rejection?.let {
            Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
                Frog(Modifier.width(40.dp))
                Text(it, Modifier.weight(1f).semantics { liveRegion = LiveRegionMode.Assertive },
                     style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Bold)
            }
        }
        Row(
            Modifier.offset { IntOffset(shake.value.dp.roundToPx(), 0) },
            Arrangement.spacedBy(10.dp), Alignment.CenterVertically,
        ) {
            OutlinedTextField(
                value = st.draft, onValueChange = vm::setDraft,
                modifier = Modifier.weight(1f).semantics { contentDescription = label },
                placeholder = { Text("Write one sentence") },
                enabled = enabled, singleLine = true, shape = RoundedCornerShape(16.dp),
                keyboardOptions = KeyboardOptions(KeyboardCapitalization.Sentences, imeAction = ImeAction.Send),
                keyboardActions = KeyboardActions(onSend = { pull() }),
            )
            ChunkyButton("Pull!", pull, style = team.button, enabled = enabled)
        }
    }
}

@Composable
private fun PassCard(team: Team, onReady: () -> Unit) = FullCard(
    team.color, { Portrait(team, Modifier.width(210.dp).background(Storybook.Sky, CircleShape).padding(20.dp)) },
) {
    Text("Pass to the ${team.label}!", Modifier.semantics { heading() }, color = Color.White,
         style = MaterialTheme.typography.displaySmall, textAlign = TextAlign.Center)
    Text("Other team, no peeking!", color = Color.White, style = MaterialTheme.typography.titleMedium)
    ChunkyButton("We're ready", onReady, style = ChunkyStyle.Sunny)
}

/** First launch only: the model file is copied out of the app and checked. */
@Composable
fun Unpacking(progress: Float) = FullCard(Storybook.Sun, { Frog(Modifier.width(150.dp)) }) {
    Text("Unpacking the storybook", Modifier.semantics { heading() },
         style = MaterialTheme.typography.headlineLarge, textAlign = TextAlign.Center)
    LinearProgressIndicator({ progress }, Modifier.fillMaxWidth().height(16.dp), Storybook.Bear, Storybook.Paper)
    Text("${(progress * 100).toInt()}%", style = MaterialTheme.typography.titleLarge)
    Text("This happens once. Everything stays on your phone, no internet needed.", textAlign = TextAlign.Center,
         style = MaterialTheme.typography.bodyLarge)
}

@Composable
private fun FullCard(color: Color, picture: @Composable () -> Unit, content: @Composable () -> Unit) {
    if (color != Storybook.Sun) LightBarIcons()
    BoxWithConstraints(
        Modifier.fillMaxSize().background(color).windowInsetsPadding(WindowInsets.safeDrawing), Alignment.Center,
    ) {
        val words = @Composable { m: Modifier ->
            Column(m, Arrangement.spacedBy(18.dp), Alignment.CenterHorizontally) { content() }
        }
        val scroll = Modifier.verticalScroll(rememberScrollState()).padding(28.dp)
        if (maxWidth > 600.dp) {
            Row(scroll, Arrangement.spacedBy(28.dp), Alignment.CenterVertically) {
                picture()
                words(Modifier.weight(1f))
            }
        } else {
            Column(scroll, Arrangement.spacedBy(18.dp), Alignment.CenterHorizontally) {
                picture()
                words(Modifier)
            }
        }
    }
}

@Composable
private fun Result(st: GameUiState, onAgain: () -> Unit, onHome: () -> Unit, onWin: () -> Unit) {
    val winner = Referee.clearWinner(st)
    val clock = celebrationClock { if (winner != null) onWin() }
    val title = @Composable {
        Text(Referee.headline(st), Modifier.fillMaxWidth().padding(16.dp, 12.dp, 16.dp, 0.dp).semantics { heading() },
             style = MaterialTheme.typography.displayMedium, textAlign = TextAlign.Center)
        Text(Referee.verdict(st), Modifier.fillMaxWidth().padding(24.dp, 4.dp),
             style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
    }
    val scene = @Composable { TugScene(Modifier.fillMaxWidth(), st.relative, winner = winner, clock = clock) }
    val rest = @Composable {
        Recap(st.clues)
        Row(Modifier.fillMaxWidth().padding(16.dp), Arrangement.spacedBy(12.dp, Alignment.CenterHorizontally)) {
            ChunkyButton("Rematch", onAgain, style = ChunkyStyle.Sunny)
            ChunkyButton("Home", onHome)
        }
    }
    BoxWithConstraints(Modifier.fillMaxSize().background(Storybook.Grass)) {
        val safeTop = Modifier.windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top))
        val safeBottom = Modifier.windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom))
        if (maxWidth > 600.dp) {
            Row {
                Column(Modifier.weight(1f).fillMaxHeight().background(Storybook.Sky)
                    .verticalScroll(rememberScrollState()).then(safeTop)) { title(); scene() }
                Column(Modifier.weight(1f).fillMaxHeight().verticalScroll(rememberScrollState())
                    .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Vertical + WindowInsetsSides.End)),
                    Arrangement.Center) { rest() }
            }
        } else {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Column(Modifier.background(Storybook.Sky).then(safeTop)) { title() }
                scene()
                Column(safeBottom) { rest() }
            }
        }
        if (winner != null) Confetti(Referee.confetti(st), winner.color, clock, Modifier.matchParentSize())
    }
}

/** Every clue with the way it moved the rope: bar to the left for bears, to the right for foxes. */
@Composable
private fun Recap(clues: List<Clue>) {
    Column(
        Modifier.fillMaxWidth().padding(horizontal = 16.dp)
            .background(Storybook.Paper, RoundedCornerShape(18.dp)).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        clues.zip(Referee.pulls(clues)).forEach { (c, pull) ->
            Row(Modifier.semantics(mergeDescendants = true) {}, Arrangement.spacedBy(10.dp), Alignment.CenterVertically) {
                Text(c.text, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                PullBar(pull)
            }
        }
    }
}

@Composable
private fun PullBar(pull: Double) {
    val length = (abs(pull) / 3.0).coerceAtMost(1.0).toFloat() * 46f
    Box(
        Modifier.width(92.dp).height(14.dp).background(Color(0xFFE3E8F0), CircleShape)
            .semantics { contentDescription = Referee.pullText(pull) },
    ) {
        Box(
            Modifier.offset(x = (if (pull > 0) 46f - length else 46f).dp).width(length.dp).height(14.dp)
                .background(if (pull > 0) Storybook.Bear else Storybook.Fox, CircleShape),
        )
    }
}

@Composable
private fun HowItWorks() {
    Column(
        Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 22.dp).padding(bottom = 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("How it works", Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineMedium)
        for (p in HELP) Text(p, style = MaterialTheme.typography.bodyLarge)
    }
}

/** The honest note of ADR-026 (P10-AC12), from the Phase 8b and 8c results. */
private val HELP = listOf(
    "A small language model reads all the clues so far, then the sentence, and compares how likely each " +
        "team's word is as the next word. The rope shows how far the clues moved it from the start.",
    "It mostly follows which words go together in children's stories. Word order and \"not X\" clues " +
        "usually do not work: in our tests it read negation inside a sentence close to chance.",
    "The mud between the white posts means too close to call. Small moves are noise: even neutral " +
        "sentences shift the odds by more than 2:1 about half the time.",
    "You may not use either team's word, or a word that starts or ends with it.",
)
