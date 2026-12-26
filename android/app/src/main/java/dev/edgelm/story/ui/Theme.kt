package dev.edgelm.story.ui

import androidx.activity.compose.LocalActivity
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.core.view.WindowCompat
import dev.edgelm.story.R

/** Storybook palette (ADR-027, docs/ui_mockup). ThemeTest checks the text pairs for contrast. */
object Storybook {
    val Ink = Color(0xFF1D2C4D)
    val Sky = Color(0xFF8ED4F5)
    val Grass = Color(0xFF69B84A)
    val Paper = Color(0xFFFFFEF9)
    val Bear = Color(0xFF1C5CAB)
    val BearEdge = Color(0xFF0F3C76)
    val Fox = Color(0xFFC93517)
    val FoxEdge = Color(0xFF862009)
    val Sun = Color(0xFFFFCB3D)
    val SunEdge = Color(0xFFC48F0C)
    val Night = Color(0xFF5A4BB0) // story mode: bedtime
    val PageEdge = Color(0xFFD8D2EA)
}

@OptIn(ExperimentalTextApi::class)
private fun variable(res: Int, vararg weights: Int) = FontFamily(
    weights.map {
        Font(res, FontWeight(it), variationSettings = FontVariation.Settings(FontVariation.weight(it)))
    },
)

/** Bundled variable fonts (SIL OFL 1.1, licences in assets/licenses): nothing is downloaded. */
val Display = variable(R.font.baloo2, 700, 800)
val Body = variable(R.font.nunito, 500, 700, 800)

private val Colors = lightColorScheme(
    primary = Storybook.Bear, onPrimary = Color.White,
    secondary = Storybook.Sun, onSecondary = Storybook.Ink,
    tertiary = Storybook.Fox, onTertiary = Color.White,
    background = Storybook.Paper, onBackground = Storybook.Ink,
    surface = Storybook.Paper, onSurface = Storybook.Ink, onSurfaceVariant = Storybook.Ink,
    outline = Storybook.Ink, error = Storybook.Fox, onError = Color.White,
)

private val Type = Typography().run {
    fun TextStyle.display() = copy(fontFamily = Display, fontWeight = FontWeight.ExtraBold)
    fun TextStyle.body(w: FontWeight) = copy(fontFamily = Body, fontWeight = w)
    copy(
        displayLarge = displayLarge.display(), displayMedium = displayMedium.display(),
        displaySmall = displaySmall.display(), headlineLarge = headlineLarge.display(),
        headlineMedium = headlineMedium.display(), headlineSmall = headlineSmall.display(),
        titleLarge = titleLarge.display(), titleMedium = titleMedium.display(),
        titleSmall = titleSmall.display(),
        bodyLarge = bodyLarge.body(FontWeight.Medium), bodyMedium = bodyMedium.body(FontWeight.Medium),
        bodySmall = bodySmall.body(FontWeight.Medium), labelLarge = labelLarge.body(FontWeight.Bold),
        labelMedium = labelMedium.body(FontWeight.Bold), labelSmall = labelSmall.body(FontWeight.Bold),
    )
}

/** One light look in both system themes: the storybook is a daytime scene. */
@Composable
fun StorybookTheme(content: @Composable () -> Unit) =
    MaterialTheme(colorScheme = Colors, typography = Type, content = content)

/** White status and navigation icons while a dark-ground screen is showing (dark icons otherwise). */
@Composable
fun LightBarIcons() {
    val window = LocalActivity.current?.window ?: return
    DisposableEffect(window) {
        val bars = WindowCompat.getInsetsController(window, window.decorView)
        bars.isAppearanceLightStatusBars = false
        bars.isAppearanceLightNavigationBars = false
        onDispose {
            bars.isAppearanceLightStatusBars = true
            bars.isAppearanceLightNavigationBars = true
        }
    }
}
