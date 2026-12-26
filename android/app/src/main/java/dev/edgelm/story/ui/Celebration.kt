package dev.edgelm.story.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.unit.dp
import kotlin.math.sin
import kotlin.random.Random

/** Length of the one-off celebration in seconds. After it, the result screen is still. */
const val CELEBRATION_S = 4.2f

/**
 * Seconds since the result appeared, up to [CELEBRATION_S]. Runs once, and not again after a
 * rotation. With "remove animations" on it goes straight to the end: the final picture, no confetti.
 */
@Composable
fun celebrationClock(onStart: () -> Unit): () -> Float {
    var played by rememberSaveable { mutableStateOf(false) }
    val clock = remember { Animatable(if (played) CELEBRATION_S else 0f) }
    LaunchedEffect(Unit) {
        if (!played) {
            played = true
            onStart()
            clock.animateTo(CELEBRATION_S, tween((CELEBRATION_S * 1000).toInt(), easing = LinearEasing))
        }
    }
    return { clock.value }
}

private class Piece(rng: Random) {
    val x = rng.nextFloat()
    val delay = rng.nextFloat() * 1.1f
    val fall = 2.2f + rng.nextFloat() * 0.8f
    val spin = 200f + rng.nextFloat() * 400f
    val sway = rng.nextFloat() * 6.28f
}

/** [count] paper pieces in the winner's colours. Drawn only, so touches pass through. */
@Composable
fun Confetti(count: Int, color: Color, clock: () -> Float, modifier: Modifier = Modifier) {
    val pieces = remember(count) { Random(count).let { rng -> List(count) { Piece(rng) } } }
    val colors = listOf(color, Storybook.Sun, Storybook.Paper)
    Canvas(modifier) {
        val w = 10.dp.toPx()
        val h = 14.dp.toPx()
        val now = clock()
        pieces.forEachIndexed { i, p ->
            val t = (now - p.delay) / p.fall
            if (t <= 0f || t >= 1f) return@forEachIndexed
            val at = Offset(p.x * size.width + sin(t * 9f + p.sway) * w, t * (size.height + 2 * h) - h)
            rotate(t * p.spin, at) {
                drawRoundRect(colors[i % 3], at - Offset(w / 2, h / 2), Size(w, h), CornerRadius(w / 4))
            }
        }
    }
}
