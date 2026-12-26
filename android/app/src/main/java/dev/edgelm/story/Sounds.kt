package dev.edgelm.story

import android.content.Context
import android.media.AudioAttributes
import android.media.SoundPool
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/** A moment that gets a vibration, and a sound when sounds are on. */
enum class Cue(val sound: Int) {
    Pull(R.raw.pull), Rejected(R.raw.ribbit), Win(R.raw.win);

    companion object {
        /** The cue for a change of game state, if any. [Win] belongs to the result screen instead. */
        fun between(old: GameUiState, new: GameUiState): Cue? = when {
            new.clues.size > old.clues.size -> Pull
            new.rejection != null && new.rejection != old.rejection -> Rejected
            else -> null
        }
    }
}

/** Bundled game sounds. Off until the player turns them on; the choice is remembered. */
class Sounds(context: Context) {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)
    private val player = SoundPool.Builder().setMaxStreams(2).setAudioAttributes(
        AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build(),
    ).build()
    private val ids = Cue.entries.associateWith { player.load(context, it.sound, 1) }

    var on by mutableStateOf(prefs.getBoolean("sound", false))
        private set

    fun toggle() {
        on = !on
        prefs.edit().putBoolean("sound", on).apply()
        play(Cue.Pull)
    }

    fun play(cue: Cue) {
        if (on) player.play(ids.getValue(cue), 1f, 1f, 1, 0, 1f)
    }

    fun close() = player.release()
}
