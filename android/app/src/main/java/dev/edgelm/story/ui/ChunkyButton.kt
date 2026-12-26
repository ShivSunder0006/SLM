package dev.edgelm.story.ui

import androidx.compose.animation.core.animateDpAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.LocalIndication
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp

/** Face, lower edge and text colour of a [ChunkyButton]. */
enum class ChunkyStyle(val face: Color, val edge: Color, val text: Color) {
    Bear(Storybook.Bear, Storybook.BearEdge, Color.White),
    Fox(Storybook.Fox, Storybook.FoxEdge, Color.White),
    Sunny(Storybook.Sun, Storybook.SunEdge, Storybook.Ink),
}

private val EDGE = 6.dp
private val SHAPE = RoundedCornerShape(20.dp)

/** Storybook button: a coloured face on a darker edge; pressing pushes the face down onto it. */
@Composable
fun ChunkyButton(
    label: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    detail: String? = null,
    style: ChunkyStyle = ChunkyStyle.Bear,
    enabled: Boolean = true,
) {
    val touches = remember { MutableInteractionSource() }
    val pressed by touches.collectIsPressedAsState()
    val drop by animateDpAsState(if (pressed) EDGE - 1.dp else 0.dp, label = "press")
    Box(
        modifier
            .alpha(if (enabled) 1f else 0.55f)
            .clip(SHAPE)
            .clickable(touches, LocalIndication.current, enabled, role = Role.Button, onClick = onClick),
        propagateMinConstraints = true,
    ) {
        Box(Modifier.matchParentSize().padding(top = EDGE).background(style.edge, SHAPE))
        Column(
            Modifier
                .padding(bottom = EDGE)
                .offset { IntOffset(0, drop.roundToPx()) }
                .background(style.face, SHAPE)
                .heightIn(min = 48.dp)
                .padding(horizontal = 20.dp, vertical = 12.dp),
            horizontalAlignment = if (detail == null) Alignment.CenterHorizontally else Alignment.Start,
        ) {
            Text(label, color = style.text, style = MaterialTheme.typography.headlineSmall)
            detail?.let {
                Text(it, Modifier.fillMaxWidth(), color = style.text, style = MaterialTheme.typography.labelLarge)
            }
        }
    }
}
