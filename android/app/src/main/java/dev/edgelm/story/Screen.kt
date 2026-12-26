package dev.edgelm.story

/** The app's screens. Back goes to [Home]; from Home it leaves the app. */
enum class Screen {
    Home, Game, Story;

    val back: Screen? get() = if (this == Home) null else Home
}
