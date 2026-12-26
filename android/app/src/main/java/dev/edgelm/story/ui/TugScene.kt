package dev.edgelm.story.ui

import androidx.compose.animation.core.EaseInOut
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import dev.edgelm.story.GameRules
import dev.edgelm.story.Team
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

/** The scene is drawn in the mockup's own units (docs/ui_mockup) and scaled to fit. */
private const val W = 370f
private const val H = 210f
private const val MID = W / 2
private const val ROPE_Y = 138f

/** Rope travel in scene units per nat, so the puddle's posts sit exactly at ±ln 2 (ADR-026). */
private const val UNITS_PER_NAT = 25f

private val DARK = Storybook.Ink
private val BEAR_FUR = Color(0xFF8D5834)
private val BEAR_SHADE = Color(0xFF7A4A2B)
private val FOX_FUR = Color(0xFFEE8A2E)
private val MUD = Color(0xFF7B5136)
private val SPLASH = Color(0xFF43291A) // darker than the puddle, to show on brown fur
private val FOX_LEG = Color(0xFF5A2F1F)

/** A path from SVG data, filled, or stroked when [stroke] is set. */
private class Shape(d: String, val color: Color, val stroke: Float = 0f) {
    val path: Path = PathParser().parsePathString(d).toPath()
}

private class Art {
    val hills = listOf(
        Shape("M0 122Q70 62 150 108T300 92 370 108V210H0Z", Color(0xFFA5D98A)),
        Shape("M0 146Q100 108 200 138T370 126V210H0Z", Color(0xFF85C867)),
        Shape("M0 168Q180 150 370 168V210H0Z", Storybook.Grass),
    )
    val clouds = listOf(
        Shape("M40 48a14 14 0 0 1 4-27 20 20 0 0 1 37-4 16 16 0 0 1 22 14 9 9 0 0 1 0 17Z", Color.White),
        Shape("M212 40a9 9 0 0 1 3-18 14 14 0 0 1 26-3 11 11 0 0 1 14 11 6 6 0 0 1 0 10Z",
              Color.White.copy(alpha = 0.8f)),
    )
    val splash = Shape("M-30 -40Q-18 -50 -6 -40T10 -32Q-6 -20 -28 -28Z", SPLASH)
    val flag = Shape("M194 132v26l-9-6-9 6 4-24Z", Storybook.Sun)

    val bearLegs = Shape("M-14 -26L-10 -4M-2 -26L14 -6", BEAR_SHADE, 15f)
    val bearShirt = Shape("M-32 -50Q-14 -64 10 -52L12 -30Q-10 -18 -31 -30Z", Storybook.Bear)
    val bearShirtShade = Shape("M-32 -50Q-30 -40 -31 -30L-22 -24L-14 -24L-26 -36L-24 -55Z", Color(0xFF134481))
    val bearHeadShade = Shape("M-37 -84A24 24 0 0 0 -6 -56A30 30 0 0 1 -37 -84Z", BEAR_SHADE)
    val bearSmile = Shape("M-2 -66Q4 -62 9 -67", DARK, 2.5f)
    val bearArm = Shape("M-8 -48L22 -40", BEAR_FUR, 10f)

    val foxTail = Shape("M-20 -24Q-58 -18 -56 -56Q-40 -52 -34 -40Q-26 -34 -14 -34Z", FOX_FUR)
    val foxTailTip = Shape("M-56 -56Q-59 -38 -49 -30Q-46 -44 -40 -49Q-48 -54 -56 -56Z", Color.White)
    val foxLegs = Shape("M-13 -26L-9 -4M-2 -26L13 -6", FOX_LEG, 12f)
    val foxShirt = Shape("M-28 -49Q-12 -61 9 -50L10 -30Q-10 -19 -27 -30Z", Storybook.Fox)
    val foxShirtShade = Shape("M-28 -49Q-26 -39 -27 -30L-20 -25L-12 -24L-23 -36L-21 -54Z", Color(0xFF8F240D))
    val foxEars = Shape("M-34 -80L-34 -112L-14 -97ZM-4 -98L10 -112L13 -84Z", FOX_FUR)
    val foxEarsIn = Shape("M-30 -88L-30 -103L-20 -95ZM2 -97L8 -104L9 -90Z", FOX_LEG)
    val foxHead = Shape("M-36 -82Q-30 -101 -10 -101Q10 -100 14 -84L30 -69Q14 -55 -8 -55Q-32 -58 -36 -82Z", FOX_FUR)
    val foxCheeks = Shape("M-34 -74Q-20 -76 -8 -68Q8 -76 30 -69Q14 -55 -8 -55Q-28 -57 -34 -74Z", Color.White)
    val foxArm = Shape("M-8 -48L22 -40", FOX_LEG, 10f)
}

private fun DrawScope.shape(s: Shape) =
    if (s.stroke > 0f) drawPath(s.path, s.color, style = Stroke(s.stroke, cap = StrokeCap.Round))
    else drawPath(s.path, s.color)

private fun DrawScope.dot(x: Float, y: Float, r: Float, c: Color) = drawCircle(c, r, Offset(x, y))

private fun DrawScope.oval(x: Float, y: Float, rx: Float, ry: Float, c: Color) =
    drawOval(c, Offset(x - rx, y - ry), Size(2 * rx, 2 * ry))

/** Mud on whoever was pulled in; the same splashes fit both animals. */
private fun DrawScope.mud(a: Art, alpha: Float) {
    val c = SPLASH.copy(alpha = alpha)
    dot(-20f, -78f, 7f, c); dot(-6f, -94f, 5f, c); dot(6f, -10f, 7f, c)
    drawPath(a.splash.path, c)
}

/** Bear facing right; the origin is between its feet. */
private fun DrawScope.bear(a: Art) {
    shape(a.bearLegs)
    rotate(-12f, Offset(-10f, -42f)) { oval(-10f, -42f, 21f, 25f, BEAR_FUR) }
    shape(a.bearShirt); shape(a.bearShirtShade)
    dot(-31f, -94f, 9f, BEAR_SHADE); dot(1f, -98f, 9f, BEAR_FUR); dot(1f, -98f, 4.5f, Color(0xFFD9A878))
    dot(-14f, -78f, 24f, BEAR_FUR); shape(a.bearHeadShade)
    oval(1f, -71f, 13f, 10f, Color(0xFFE6BD92)); oval(9f, -76f, 5f, 4f, DARK)
    dot(-11f, -84f, 3.2f, DARK); dot(4f, -86f, 3f, DARK)
    shape(a.bearSmile)
}

/** Fox facing right; the origin is between its feet. */
private fun DrawScope.fox(a: Art) {
    shape(a.foxTail); shape(a.foxTailTip); shape(a.foxLegs)
    rotate(-12f, Offset(-9f, -40f)) { oval(-9f, -40f, 18f, 23f, FOX_FUR) }
    shape(a.foxShirt); shape(a.foxShirtShade)
    shape(a.foxEars); shape(a.foxEarsIn); shape(a.foxHead); shape(a.foxCheeks)
    dot(29f, -69f, 4.5f, DARK); dot(-9f, -82f, 3.2f, DARK); dot(8f, -83f, 3f, DARK)
}

/** Rope shown up to this far from the start, in nats; stronger pulls stay at the end. */
private const val MAX_NATS = 4.0

/** Teams slide less than the rope, so both stay in the picture. */
private const val TEAM_SLIDE = 0.3f

/**
 * Bears (left) and foxes pulling over the "too close to call" puddle. The rope knot sits at the
 * [relative] score in nats: positive pulls left, to the bears. While [pulling], both teams heave.
 * With a [winner], its team hops and the other sits muddy, timed by [clock] (seconds).
 */
@Composable
fun TugScene(
    modifier: Modifier = Modifier,
    relative: Double = 0.0,
    pulling: Boolean = false,
    driftingClouds: Boolean = false,
    winner: Team? = null,
    clock: () -> Float = { CELEBRATION_S },
) {
    val rope by animateFloatAsState(
        -relative.coerceIn(-MAX_NATS, MAX_NATS).toFloat() * UNITS_PER_NAT,
        spring(dampingRatio = 0.5f, stiffness = 60f), label = "rope",
    )
    val heave = if (pulling) loop(4f, 280, "heave") else null
    val art = remember { Art() }
    val drift = if (driftingClouds) loop(26f, 16_000, "drift") else null
    Canvas(
        modifier.aspectRatio(W / H).semantics {
            contentDescription = "Two bears and two foxes pulling a rope over a mud puddle"
        },
    ) {
        clipRect {
            drawRect(Storybook.Sky)
            scale(size.width / W, size.height / H, Offset.Zero) {
                dot(318f, 34f, 22f, Storybook.Sun)
                translate(left = drift?.value ?: 0f) { art.clouds.forEach { shape(it) } }
                art.hills.forEach { shape(it) }
                puddle()
                val bears = listOf(46f, 112f)
                val foxes = listOf(46f, 118f)
                val slide = rope * TEAM_SLIDE
                val lean = heave?.value ?: 0f
                val now = if (winner == null) 0f else clock()
                val sunk = (now / 0.5f).coerceAtMost(1f)
                fun DrawScope.posed(team: Team, i: Int, draw: DrawScope.() -> Unit) = when (winner) {
                    null -> draw()
                    team -> translate(top = -hop(now, i), block = draw)
                    else -> rotate(16f * sunk, Offset.Zero, draw)
                }
                fun DrawScope.everyone(bear: DrawScope.() -> Unit, fox: DrawScope.() -> Unit) {
                    bears.forEachIndexed { i, x -> translate(x + slide - lean, 178f) { posed(Team.A, i, bear) } }
                    foxes.forEachIndexed { i, x -> mirrored(x - slide - lean) { posed(Team.B, i, fox) } }
                }
                everyone(
                    { bear(art); if (winner == Team.B) mud(art, sunk) },
                    { fox(art); if (winner == Team.A) mud(art, sunk) },
                )
                translate(left = rope, top = lean / 2) { rope(art) }
                everyone({ shape(art.bearArm) }, { shape(art.foxArm) })
            }
        }
    }
}

/** Height of the [i]th winner's hop: two a second, out of step, dying away by the end. */
private fun hop(now: Float, i: Int): Float =
    16f * abs(sin(PI.toFloat() * (2f * now + 0.35f * i))) * ((CELEBRATION_S - now) / 0.6f).coerceIn(0f, 1f)

/** 0 to [to] and back, forever. Ends at once when the phone's "remove animations" setting is on. */
@Composable
private fun loop(to: Float, millis: Int, label: String): State<Float> =
    rememberInfiniteTransition(label).animateFloat(
        0f, to, infiniteRepeatable(tween(millis, easing = EaseInOut), RepeatMode.Reverse), label,
    )

/** Draws at [x] units from the right edge, facing left. */
private fun DrawScope.mirrored(x: Float, draw: DrawScope.() -> Unit) = withTransform({
    translate(W - x, 178f)
    scale(-1f, 1f, Offset.Zero)
}, draw)

private fun DrawScope.puddle() {
    val zone = GameRules.CLOSE_ZONE.toFloat() * UNITS_PER_NAT
    oval(MID, 184f, zone + 11f, 11f, Color(0xFF5D3B26))
    oval(MID, 185f, zone + 8f, 8f, MUD)
    for (x in listOf(MID - zone, MID + zone)) {
        drawLine(Storybook.Paper, Offset(x, 168f), Offset(x, 190f), 4f, StrokeCap.Round)
    }
}

private fun DrawScope.rope(a: Art) {
    drawLine(Color(0xFF8A6A35), Offset(-W, ROPE_Y), Offset(2 * W, ROPE_Y), 8f)
    drawLine(Color(0xFFE2BD74), Offset(-W, ROPE_Y - 1), Offset(2 * W, ROPE_Y - 1), 5f,
             pathEffect = PathEffect.dashPathEffect(floatArrayOf(9f, 3f)))
    shape(a.flag)
    dot(MID, ROPE_Y, 9.2f, DARK); dot(MID, ROPE_Y, 6.8f, Storybook.Sun)
}

private class FrogArt {
    val chin = Shape("M4 46A36 25 0 0 0 76 46A40 20 0 0 1 4 46Z", Color(0xFF2F7434))
    val smile = Shape("M20 45Q40 60 60 45", DARK, 3.5f)
}

/** The frog referee. Decorative: the words next to it carry the meaning. */
@Composable
fun Frog(modifier: Modifier = Modifier) {
    val art = remember { FrogArt() }
    Canvas(modifier.aspectRatio(80f / 72f)) {
        scale(size.width / 80f, size.height / 72f, Offset.Zero) {
            val green = Color(0xFF3F9142)
            oval(40f, 46f, 36f, 25f, green); shape(art.chin)
            for (x in listOf(20f, 60f)) dot(x, 20f, 14f, green)
            for (x in listOf(21f, 59f)) dot(x, 19f, 9f, Color.White)
            for (x in listOf(23f, 57f)) dot(x, 20f, 4.5f, DARK)
            shape(art.smile)
            for (x in listOf(14f, 66f)) dot(x, 42f, 5f, Color(0xFFF79B8B))
        }
    }
}

/** One bear or fox on its own, for the "pass the phone" card. Decorative. */
@Composable
fun Portrait(team: Team, modifier: Modifier = Modifier) {
    val art = remember { Art() }
    Canvas(modifier.aspectRatio(1f)) {
        scale(size.width / 130f, size.height / 130f, Offset.Zero) {
            translate(if (team == Team.A) 76f else 80f, 122f) {
                if (team == Team.A) { bear(art); shape(art.bearArm) } else { fox(art); shape(art.foxArm) }
            }
        }
    }
}
