/*
 * Copyright (C) 2024-2026 The FlorisBoard Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package dev.patrickgold.florisboard.ime.media.emoji

import android.content.Context
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.nlp.EmojiSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.SuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.SuggestionProvider
import dev.patrickgold.florisboard.lib.FlorisLocale
import io.github.reactivecircus.cache4k.Cache
import org.k3lp.runtime.K3Content
import java.util.Locale

/**
 * Provides emoji suggestions within a text input context:
 * 1. Explicit `:shortcode` queries (e.g. `:fire` -> 🔥) searching the full locale emoji catalog.
 * 2. Live contextual emoji suggestions when typing or gliding everyday words (e.g. `pizza` -> 🍕,
 *    `thanks` -> 🙏, `lol` -> 😂) surfaced non-intrusively in the Smartbar.
 */
class EmojiSuggestionProvider(private val context: Context) : SuggestionProvider {
    override val providerId = "org.florisboard.nlp.providers.emoji"

    private val prefs by FlorisPreferenceStore
    private val lettersRegex = "^[A-Za-z]*$".toRegex()

    private val cachedEmojiMappings = Cache.Builder<FlorisLocale, EmojiDataBySkinTone>().build()

    override suspend fun create() {
    }

    override suspend fun preload(subtype: Subtype) {
        subtype.locales().forEach { locale ->
            cachedEmojiMappings.get(locale) {
                EmojiData.get(context, locale).bySkinTone
            }
        }
    }

    override suspend fun suggest(
        subtype: Subtype,
        content: K3Content,
        maxCandidateCount: Int,
        isPrivateSession: Boolean,
    ): List<SuggestionCandidate> {
        val preferredSkinTone = prefs.emoji.preferredSkinTone.get()
        val showName = prefs.emoji.suggestionCandidateShowName.get()
        val textBefore = content.surroundingText.textBefore

        // 1. Explicit :shortcode mode (works via compositionText OR surroundingText.textBefore)
        val colonQuery = extractColonQuery(content.compositionText ?: textBefore)
        if (colonQuery != null) {
            val emojis = cachedEmojiMappings.get(subtype.primaryLocale)?.get(preferredSkinTone) ?: emptyList()
            return emojis.searchByInput(
                query = colonQuery,
                limit = maxCandidateCount.toLong(),
                transform = { emoji ->
                    EmojiSuggestionCandidate(
                        emoji = emoji,
                        showName = showName,
                        sourceProvider = this@EmojiSuggestionProvider,
                    )
                },
            )
        }

        // 2. Live contextual emoji suggestions for normal typed/glided words
        if (!prefs.emoji.contextualSuggestions.get() || content.selection.isNotCollapsed()) {
            return emptyList()
        }
        val word = extractContextualWord(textBefore) ?: return emptyList()
        return suggestContextualForWord(word, maxCount = 2)
    }

    /**
     * Fast O(1) contextual emoji lookup for a single typed or glide-committed word.
     */
    fun suggestContextualForWord(word: String, maxCount: Int = 2): List<EmojiSuggestionCandidate> {
        if (maxCount <= 0 || !prefs.emoji.contextualSuggestions.get()) return emptyList()
        val normalized = normalizeLookupWord(word) ?: return emptyList()
        val glyphs = lookupContextualEmojis(normalized)
        if (glyphs.isEmpty()) return emptyList()
        return glyphs.take(maxCount).map { glyph ->
            EmojiSuggestionCandidate(
                emoji = Emoji(value = glyph, name = normalized, keywords = emptyList()),
                showName = false,
                sourceProvider = this@EmojiSuggestionProvider,
            )
        }
    }

    override suspend fun notifySuggestionAccepted(subtype: Subtype, candidate: SuggestionCandidate) {
        val updateHistory = prefs.emoji.suggestionUpdateHistory.get()
        if (!updateHistory || candidate !is EmojiSuggestionCandidate) {
            return
        }
        EmojiHistoryHelper.markEmojiUsed(prefs, candidate.emoji)
    }

    override suspend fun notifySuggestionReverted(subtype: Subtype, candidate: SuggestionCandidate) {
        // No-op
    }

    override suspend fun removeSuggestion(subtype: Subtype, candidate: SuggestionCandidate) = false

    override suspend fun getListOfWords(subtype: Subtype) = emptyList<String>()

    override suspend fun getFrequencyForWord(subtype: Subtype, word: String) = 0.0

    override suspend fun destroy() {
        cachedEmojiMappings.invalidateAll()
    }

    private fun extractColonQuery(text: CharSequence): String? {
        val prefix = prefs.emoji.suggestionType.get().prefix
        if (prefix.isEmpty()) return null
        val str = text.toString()
        val minLen = prefs.emoji.suggestionQueryMinLength.get()
        val tokenStart = str.lastIndexOfAny(charArrayOf(' ', '\n', '\t')) + 1
        val token = str.substring(tokenStart)
        if (!token.startsWith(prefix)) return null
        val query = token.substring(prefix.length)
        if (query.length < minLen || !lettersRegex.matches(query)) return null
        return query
    }

    companion object {
        internal fun extractContextualWord(textBefore: String): String? {
            if (textBefore.isEmpty()) return null
            // Allow matching either the active word being typed ("fire") or the word right before
            // a single trailing space ("fire ") so both tap and glide feel seamless.
            var end = textBefore.length
            if (end > 0 && textBefore[end - 1] == ' ') {
                end--
            }
            var start = end
            while (start > 0 && (textBefore[start - 1].isLetterOrDigit() || textBefore[start - 1] == '\'')) {
                start--
            }
            if (start >= end) return null
            return textBefore.substring(start, end)
        }

        internal fun normalizeLookupWord(raw: String): String? {
            val cleaned = raw.trim().lowercase(Locale.ROOT)
            if (cleaned.length < 2) return null
            return cleaned
        }

        internal fun lookupContextualEmojis(normalizedWord: String): List<String> {
            CONTEXTUAL_EMOJI_MAP[normalizedWord]?.let { return it }
            // Simple plural stem fallback ("pizzas" -> "pizza", "dogs" -> "dog", "hearts" -> "heart")
            if (normalizedWord.length >= 4 && normalizedWord.endsWith('s') && !normalizedWord.endsWith("ss")) {
                val singular = normalizedWord.dropLast(1)
                CONTEXTUAL_EMOJI_MAP[singular]?.let { return it }
            }
            return emptyList()
        }

        private val CONTEXTUAL_EMOJI_MAP: Map<String, List<String>> = mapOf(
            // Reactions & emotions
            "lol" to listOf("😂", "🤣"),
            "lmao" to listOf("🤣", "😂"),
            "haha" to listOf("😂", "😄"),
            "hahaha" to listOf("😂", "🤣"),
            "laugh" to listOf("😂", "😆"),
            "laughing" to listOf("😂", "🤣"),
            "funny" to listOf("😂", "😆"),
            "smile" to listOf("😊", "😁"),
            "happy" to listOf("😊", "🥳"),
            "love" to listOf("❤️", "😍"),
            "heart" to listOf("❤️", "💖"),
            "kiss" to listOf("😘", "💋"),
            "hug" to listOf("🤗", "🫂"),
            "wink" to listOf("😉"),
            "blush" to listOf("😊", "😳"),
            "cool" to listOf("😎", "🔥"),
            "nice" to listOf("👍", "😎"),
            "awesome" to listOf("🔥", "🤩"),
            "amazing" to listOf("🤩", "✨"),
            "great" to listOf("👍", "🎉"),
            "perfect" to listOf("👌", "💯"),
            "yes" to listOf("👍", "✅"),
            "yep" to listOf("👍"),
            "yeah" to listOf("👍", "🙌"),
            "ok" to listOf("👌", "👍"),
            "okay" to listOf("👌", "👍"),
            "thumbs" to listOf("👍", "👎"),
            "clap" to listOf("👏"),
            "cheers" to listOf("🍻", "🥂"),
            "congrats" to listOf("🎉", "🥳"),
            "congratulations" to listOf("🎉", "🥳"),
            "party" to listOf("🎉", "🥳"),
            "celebrate" to listOf("🎉", "🥂"),
            "birthday" to listOf("🎂", "🎉"),
            "thanks" to listOf("🙏", "😊"),
            "thank" to listOf("🙏"),
            "please" to listOf("🙏", "🥺"),
            "sorry" to listOf("😅", "🙏"),
            "oops" to listOf("😬", "😅"),
            "sad" to listOf("😢", "😔"),
            "cry" to listOf("😭", "😢"),
            "crying" to listOf("😭", "😢"),
            "angry" to listOf("😠", "😤"),
            "mad" to listOf("😡", "😤"),
            "wow" to listOf("😮", "🤯"),
            "whoa" to listOf("🤯", "😮"),
            "mindblown" to listOf("🤯"),
            "think" to listOf("🤔"),
            "thinking" to listOf("🤔", "💭"),
            "hmm" to listOf("🤔"),
            "shrug" to listOf("🤷"),
            "dunno" to listOf("🤷"),
            "eyes" to listOf("👀"),
            "look" to listOf("👀"),
            "tired" to listOf("😴", "🥱"),
            "sleep" to listOf("😴", "💤"),
            "sleepy" to listOf("😴", "🥱"),
            "sick" to listOf("🤒", "🤢"),
            "nervous" to listOf("😬", "😅"),
            "sweat" to listOf("😅", "💦"),
            "awkward" to listOf("😬", "😅"),
            "skull" to listOf("💀"),
            "dead" to listOf("💀", "☠️"),
            "ghost" to listOf("👻"),
            "poop" to listOf("💩"),
            "nerd" to listOf("🤓"),
            "salute" to listOf("🫡"),
            "peace" to listOf("✌️"),
            "wave" to listOf("👋"),
            "hey" to listOf("👋"),
            "hello" to listOf("👋"),
            "bye" to listOf("👋"),

            // Food & drink
            "coffee" to listOf("☕"),
            "tea" to listOf("🍵", "☕"),
            "pizza" to listOf("🍕"),
            "taco" to listOf("🌮"),
            "burger" to listOf("🍔"),
            "fries" to listOf("🍟"),
            "sushi" to listOf("🍣"),
            "ramen" to listOf("🍜"),
            "pasta" to listOf("🍝"),
            "steak" to listOf("🥩"),
            "chicken" to listOf("🍗", "🐔"),
            "salad" to listOf("🥗"),
            "bread" to listOf("🍞", "🥖"),
            "cheese" to listOf("🧀"),
            "cake" to listOf("🎂", "🍰"),
            "cookie" to listOf("🍪"),
            "donut" to listOf("🍩"),
            "chocolate" to listOf("🍫"),
            "icecream" to listOf("🍦"),
            "apple" to listOf("🍎"),
            "banana" to listOf("🍌"),
            "avocado" to listOf("🥑"),
            "peach" to listOf("🍑"),
            "beer" to listOf("🍺", "🍻"),
            "wine" to listOf("🍷"),
            "cocktail" to listOf("🍸", "🍹"),
            "champagne" to listOf("🥂", "🍾"),
            "water" to listOf("💧", "🚰"),
            "lunch" to listOf("🥪", "🍽️"),
            "dinner" to listOf("🍽️", "🍝"),
            "breakfast" to listOf("🥞", "☕"),

            // Nature, weather & animals
            "fire" to listOf("🔥"),
            "lit" to listOf("🔥"),
            "hot" to listOf("🔥", "🥵"),
            "cold" to listOf("🥶", "❄️"),
            "snow" to listOf("❄️", "⛄"),
            "rain" to listOf("🌧️", "☔"),
            "sun" to listOf("☀️", "🌞"),
            "sunny" to listOf("☀️", "😎"),
            "moon" to listOf("🌙", "🌕"),
            "star" to listOf("⭐", "✨"),
            "sparkles" to listOf("✨"),
            "rainbow" to listOf("🌈"),
            "lightning" to listOf("⚡"),
            "storm" to listOf("⛈️", "⚡"),
            "flower" to listOf("🌸", "🌺"),
            "rose" to listOf("🌹"),
            "tree" to listOf("🌲", "🌳"),
            "mountain" to listOf("🏔️", "⛰️"),
            "hike" to listOf("🥾", "🏔️"),
            "hiking" to listOf("🥾", "🏔️"),
            "beach" to listOf("🏖️", "🌊"),
            "ocean" to listOf("🌊"),
            "dog" to listOf("🐶", "🐕"),
            "puppy" to listOf("🐶"),
            "cat" to listOf("🐱", "🐈"),
            "kitty" to listOf("🐱"),
            "bear" to listOf("🐻"),
            "frog" to listOf("🐸"),
            "duck" to listOf("🦆"),
            "bee" to listOf("🐝"),
            "fish" to listOf("🐟"),
            "shark" to listOf("🦈"),
            "whale" to listOf("🐳"),

            // Objects, activities & symbols
            "100" to listOf("💯"),
            "hundred" to listOf("💯"),
            "check" to listOf("✅"),
            "done" to listOf("✅", "🙌"),
            "stop" to listOf("🛑", "✋"),
            "warning" to listOf("⚠️"),
            "rocket" to listOf("🚀"),
            "launch" to listOf("🚀"),
            "money" to listOf("💰", "💵"),
            "cash" to listOf("💵", "💰"),
            "gift" to listOf("🎁"),
            "present" to listOf("🎁"),
            "trophy" to listOf("🏆"),
            "win" to listOf("🏆", "🎉"),
            "winner" to listOf("🏆", "🥇"),
            "crown" to listOf("👑"),
            "king" to listOf("👑"),
            "idea" to listOf("💡"),
            "brain" to listOf("🧠"),
            "magic" to listOf("✨", "🪄"),
            "music" to listOf("🎵", "🎶"),
            "song" to listOf("🎵", "🎶"),
            "guitar" to listOf("🎸"),
            "movie" to listOf("🎬", "🍿"),
            "popcorn" to listOf("🍿"),
            "camera" to listOf("📷"),
            "photo" to listOf("📸", "🖼️"),
            "phone" to listOf("📱"),
            "laptop" to listOf("💻"),
            "computer" to listOf("💻"),
            "code" to listOf("💻", "👨‍💻"),
            "bug" to listOf("🐛"),
            "book" to listOf("📚", "📖"),
            "car" to listOf("🚗"),
            "drive" to listOf("🚗"),
            "plane" to listOf("✈️"),
            "flight" to listOf("✈️"),
            "bike" to listOf("🚲"),
            "home" to listOf("🏠"),
            "house" to listOf("🏠"),
            "work" to listOf("💼", "💻"),
            "gym" to listOf("🏋️", "💪"),
            "workout" to listOf("💪", "🏋️"),
            "strong" to listOf("💪"),
            "muscle" to listOf("💪"),
            "run" to listOf("🏃"),
            "running" to listOf("🏃"),
            "game" to listOf("🎮"),
            "gaming" to listOf("🎮"),
            "soccer" to listOf("⚽"),
            "basketball" to listOf("🏀"),
            "football" to listOf("🏈"),
            "baseball" to listOf("⚾"),
            "golf" to listOf("⛳"),
            "tennis" to listOf("🎾"),
            "clock" to listOf("⏰", "🕒"),
            "time" to listOf("⏰"),
            "calendar" to listOf("📅"),
            "lock" to listOf("🔒"),
            "key" to listOf("🔑"),
            "pin" to listOf("📌"),
            "target" to listOf("🎯"),
            "bullseye" to listOf("🎯"),
        )
    }
}
