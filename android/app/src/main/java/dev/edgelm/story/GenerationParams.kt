package dev.edgelm.story

data class GenerationParams(
    val temperature: Float = 0.8f,
    val topK: Int = 40,
    val topP: Float = 0.95f,
    val maxTokens: Int = 300,
    val seed: Int = 42,
    val threads: Int = 4,
    val greedy: Boolean = false,
)

data class GenStats(val nPrompt: Int, val promptMs: Double, val nGen: Int, val genMs: Double) {
    val prefillTokPerSec: Double get() = if (promptMs > 0) nPrompt * 1000.0 / promptMs else 0.0
    val decodeTokPerSec: Double get() = if (genMs > 0) nGen * 1000.0 / genMs else 0.0

    companion object {
        fun parse(json: String): GenStats {
            fun num(key: String): Double =
                Regex("\"$key\":([-0-9.eE]+)").find(json)?.groupValues?.get(1)?.toDouble() ?: 0.0
            return GenStats(num("n_prompt").toInt(), num("prompt_ms"), num("n_gen").toInt(), num("gen_ms"))
        }
    }
}

sealed interface GenEvent {
    data class Token(val text: String) : GenEvent
    data class Done(val stats: GenStats) : GenEvent
    data class Error(val message: String) : GenEvent
}
