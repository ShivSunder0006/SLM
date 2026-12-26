package dev.edgelm.story

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.luminance
import dev.edgelm.story.ui.ChunkyStyle
import dev.edgelm.story.ui.Storybook
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ThemeTest {
    private fun contrast(a: Color, b: Color): Float {
        val (hi, lo) = listOf(a.luminance(), b.luminance()).sortedDescending()
        return (hi + 0.05f) / (lo + 0.05f)
    }

    /** WCAG AA for normal text (P10-AC15). */
    @Test fun textPairsAreReadable() {
        val pairs = ChunkyStyle.entries.map { it.text to it.face } + listOf(
            Storybook.Ink to Storybook.Paper, Storybook.Ink to Storybook.Sky,
            Color.White to Storybook.Night, Storybook.Bear to Storybook.Paper, Storybook.Fox to Storybook.Paper,
        )
        for ((text, ground) in pairs) assertTrue("$text on $ground", contrast(text, ground) >= 4.5f)
    }

    @Test fun backReturnsHomeThenLeaves() {
        assertEquals(Screen.Home, Screen.Game.back)
        assertEquals(Screen.Home, Screen.Story.back)
        assertNull(Screen.Home.back)
    }
}
