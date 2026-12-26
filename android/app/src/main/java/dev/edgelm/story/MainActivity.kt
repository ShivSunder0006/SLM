package dev.edgelm.story

import android.app.Application
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.edgelm.story.ui.GameScreen
import dev.edgelm.story.ui.StoryScreen

/** Holds the engine and both screens' state across configuration changes. */
class AppViewModel(app: Application) : AndroidViewModel(app) {
    val engine = LlamaEngine(app)
    val pool: List<Frame> = loadPool(app)
    val story = StoryViewModel(engine, viewModelScope)
    val game = GameViewModel(engine, viewModelScope, pool)

    override fun onCleared() = engine.close()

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
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface(Modifier.fillMaxSize()) {
                    var tab by rememberSaveable { mutableIntStateOf(0) }
                    Column(Modifier.safeDrawingPadding()) {
                        TabRow(selectedTabIndex = tab) {
                            Tab(tab == 0, { tab = 0 }, text = { Text("Tug of Words") })
                            Tab(tab == 1, { tab = 1 }, text = { Text("Story") })
                        }
                        if (tab == 0) GameScreen(vm.game) else StoryScreen(vm.story)
                    }
                }
            }
        }
    }
}
