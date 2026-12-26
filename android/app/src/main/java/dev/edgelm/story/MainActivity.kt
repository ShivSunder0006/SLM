package dev.edgelm.story

import android.app.Application
import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.edgelm.story.ui.GameScreen
import dev.edgelm.story.ui.HomeScreen
import dev.edgelm.story.ui.StoryScreen
import dev.edgelm.story.ui.StorybookTheme

/** Holds the engine and both screens' state across configuration changes. */
class AppViewModel(app: Application) : AndroidViewModel(app) {
    val engine = LlamaEngine(app)
    val pool: List<Frame> = loadPool(app)
    val story = StoryViewModel(engine, viewModelScope)
    val game = GameViewModel(engine, viewModelScope, pool)
    val sounds = Sounds(app)

    override fun onCleared() {
        engine.close()
        sounds.close()
    }

    private fun loadPool(app: Application): List<Frame> {
        val sha = ModelInstaller.assetSha256(app, POOL_ASSET)
        check(sha == BuildConfig.POOL_SHA256) { "game pool SHA-256 mismatch: $sha" }
        return GamePool.parse(app.assets.open(POOL_ASSET).bufferedReader().readText())
    }

    companion object {
        const val POOL_ASSET = "game_pool.jsonl"
    }
}

class MainActivity : ComponentActivity() {
    private val vm: AppViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        // Dark status and navigation icons: every screen has a light or mid-tone ground.
        val bars = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT)
        enableEdgeToEdge(bars, bars)
        super.onCreate(savedInstanceState)
        setContent {
            StorybookTheme {
                Surface(Modifier.fillMaxSize()) {
                    var screen by rememberSaveable { mutableStateOf(Screen.Home) }
                    val goBack = { screen.back?.let { screen = it } ?: Unit }
                    BackHandler(enabled = screen.back != null, onBack = goBack)
                    when (screen) {
                        Screen.Home -> HomeScreen({ screen = Screen.Game }, { screen = Screen.Story }, vm.sounds)
                        Screen.Game -> GameScreen(vm.game, vm.sounds, goBack)
                        Screen.Story -> WithHomeButton(goBack) { StoryScreen(vm.story) }
                    }
                }
            }
        }
    }
}

@Composable
private fun WithHomeButton(onHome: () -> Unit, content: @Composable () -> Unit) {
    Column(Modifier.safeDrawingPadding()) {
        TextButton(onClick = onHome) { Text("Home") }
        content()
    }
}
