/*
 * Copyright (C) 2026 The KBoard Contributors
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

package dev.patrickgold.florisboard.ime.nlp.latin

import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.ln
import kotlin.math.min

/**
 * Lightweight, privacy-respecting local language model per language storing:
 * - Personal word usage counts (unigrams) with stronger weighting on Smartbar corrections
 * - Personal two-word transition counts (bigrams) for context-aware glide & tap scoring
 *   as well as Smartbar next-word predictions
 * - Compact built-in English seed bigrams for day-1 disambiguation of near-identical glide paths
 *   (e.g. "I" -> "will" vs "well", "in" -> "our" vs "or", "he" -> "had" vs "he'd")
 *
 * All reads are lock-free O(1) against [ConcurrentHashMap]s so glide scoring remains sub-2ms.
 * Persistence uses atomic temp-file replacement on a background thread.
 */
class PersonalLanguageModel(
    private val lang: String,
    private val locale: Locale,
    private val storageFile: File? = null,
) {
    @Serializable
    private data class SerializedModel(
        val version: Int = 2,
        val unigrams: Map<String, Float> = emptyMap(),
        val bigrams: Map<String, Map<String, Float>> = emptyMap(),
        val trigrams: Map<String, Map<String, Float>> = emptyMap(),
        val displayCase: Map<String, String> = emptyMap(),
    )

    companion object {
        private const val MAX_UNIGRAMS = 10_000
        private const val MAX_BIGRAM_CONTEXTS = 3_000
        private const val MAX_FOLLOWERS_PER_CONTEXT = 24
        private const val MAX_TRIGRAM_CONTEXTS = 2_000
        private const val MAX_TRIGRAM_FOLLOWERS = 8
        private const val MIN_KEEP_COUNT = 0.25f
        private const val DECAY_FACTOR = 0.92f
        private const val DECAY_TRIGGER_EVENTS = 500

        // Calibrated in log-likelihood units alongside StatisticalGlideTypingClassifier's FREQ_PRIOR_WEIGHT (4.2)
        private const val PERSONAL_UNIGRAM_SCALE = 0.55f
        private const val PERSONAL_UNIGRAM_MAX_BOOST = 2.2f

        private const val PERSONAL_BIGRAM_COUNT_SCALE = 0.75f
        private const val PERSONAL_BIGRAM_PROB_SCALE = 1.40f
        private const val PERSONAL_BIGRAM_MAX_BOOST = 3.2f

        private const val PERSONAL_TRIGRAM_COUNT_SCALE = 0.65f
        private const val PERSONAL_TRIGRAM_PROB_SCALE = 1.25f
        private const val PERSONAL_TRIGRAM_MAX_BOOST = 2.2f

        // Cap combined unigram + bigram + trigram boost so strong personal habits never override
        // a clearly distinct deliberate swipe gesture.
        private const val MAX_TOTAL_CONTEXT_BOOST = 4.6f

        // Modest baseline boost for built-in English seed pairs (used as fallback when no bundled model is loaded)
        private const val SEED_BIGRAM_TOP_BOOST = 0.50f
        private const val SEED_BIGRAM_MIN_BOOST = 0.25f

        private val json = Json {
            ignoreUnknownKeys = true
            encodeDefaults = false
        }

        private val SENTENCE_BOUNDARY_CHARS = charArrayOf('.', '!', '?', '\n', '\r', ';')

        fun isWordChar(ch: Char): Boolean = ch.isLetter() || ch == '\'' || ch == '’'

        fun normalizeApostrophe(word: String): String = word.replace('’', '\'')

        fun isLearnableWord(rawWord: String): Boolean {
            val w = rawWord.trim()
            if (w.isEmpty() || w.length > 32) return false
            var hasLetter = false
            for (ch in w) {
                if (ch.isLetter()) {
                    hasLetter = true
                } else if (ch != '\'' && ch != '’' && ch != '-') {
                    return false
                }
            }
            return hasLetter
        }

        /**
         * Extracts up to two completed words (`prevPrevWord` to `prevWord`) immediately preceding
         * the cursor for glide context, stopping at sentence boundaries (`. ! ? ; \n`).
         */
        fun extractContextWordsForGlide(textBefore: CharSequence): Pair<String?, String?> {
            if (textBefore.isEmpty()) return null to null
            var end = textBefore.length
            while (end > 0 && textBefore[end - 1].isWhitespace()) {
                if (textBefore[end - 1] == '\n' || textBefore[end - 1] == '\r') return null to null
                end--
            }
            if (end == 0) return null to null
            val lastNonSpace = textBefore[end - 1]
            if (lastNonSpace in SENTENCE_BOUNDARY_CHARS || !isWordChar(lastNonSpace)) {
                return null to null
            }
            var start1 = end
            while (start1 > 0 && isWordChar(textBefore[start1 - 1])) {
                start1--
            }
            if (start1 >= end) return null to null
            val prevWord = textBefore.substring(start1, end)
            val prevPrevWord = extractWordEndingBefore(textBefore, start1)
            return prevPrevWord to prevWord
        }

        /**
         * Extracts the completed word immediately preceding the cursor for glide context.
         * Works both when a space was typed (`"I "`) and immediately after a prior glide commit (`"I"`).
         * Returns null across sentence boundaries (`. ! ? ; \n`) or empty text.
         */
        fun extractPreviousWordForGlide(textBefore: CharSequence): String? {
            return extractContextWordsForGlide(textBefore).second
        }

        /**
         * Extracts up to two completed words (`prevPrevWord` to `prevWord`) before the currently
         * composing word (or before trailing whitespace).
         */
        fun extractContextWordsBeforeActive(textBefore: CharSequence): Pair<String?, String?> {
            if (textBefore.isEmpty()) return null to null
            var idx = textBefore.length
            // Skip any active partial word currently being typed
            while (idx > 0 && isWordChar(textBefore[idx - 1])) {
                idx--
            }
            if (idx == 0) return null to null
            // Must have horizontal whitespace separating the previous word
            var sawSpace = false
            while (idx > 0 && textBefore[idx - 1].isWhitespace()) {
                if (textBefore[idx - 1] == '\n' || textBefore[idx - 1] == '\r') return null to null
                sawSpace = true
                idx--
            }
            if (!sawSpace || idx == 0) return null to null
            val prevLast = textBefore[idx - 1]
            if (prevLast in SENTENCE_BOUNDARY_CHARS || !isWordChar(prevLast)) return null to null
            var start1 = idx
            while (start1 > 0 && isWordChar(textBefore[start1 - 1])) {
                start1--
            }
            if (start1 >= idx) return null to null
            val prevWord = textBefore.substring(start1, idx)
            val prevPrevWord = extractWordEndingBefore(textBefore, start1)
            return prevPrevWord to prevWord
        }

        private fun extractWordEndingBefore(textBefore: CharSequence, wordStart: Int): String? {
            var idx = wordStart
            var sawSpace = false
            while (idx > 0 && textBefore[idx - 1].isWhitespace()) {
                if (textBefore[idx - 1] == '\n' || textBefore[idx - 1] == '\r') return null
                sawSpace = true
                idx--
            }
            if (!sawSpace || idx == 0) return null
            val ch = textBefore[idx - 1]
            if (ch in SENTENCE_BOUNDARY_CHARS || !isWordChar(ch)) return null
            var start = idx
            while (start > 0 && isWordChar(textBefore[start - 1])) {
                start--
            }
            return if (start < idx) textBefore.substring(start, idx) else null
        }

        /**
         * Extracts the completed word before the currently composing word (or before trailing whitespace).
         */
        fun extractPreviousWordBeforeActive(textBefore: CharSequence): String? {
            return extractContextWordsBeforeActive(textBefore).second
        }

        /**
         * When a user finishes typing a word by inserting space or punctuation, extracts
         * `(prevPrevWord, prevWord, completedWord)` from `textBefore` (before the delimiter is appended).
         */
        fun extractCompletedWordAndContext(textBefore: CharSequence): Triple<String?, String?, String>? {
            if (textBefore.isEmpty()) return null
            val end = textBefore.length
            if (!isWordChar(textBefore[end - 1])) return null
            var start = end
            while (start > 0 && isWordChar(textBefore[start - 1])) {
                start--
            }
            if (start == end) return null
            val completed = textBefore.substring(start, end)
            val (prevPrev, prev) = if (start > 0) extractContextWordsBeforeActive(textBefore) else (null to null)
            return Triple(prevPrev, prev, completed)
        }

        /**
         * When a user finishes typing a word by inserting space or punctuation, extracts
         * `(prevWord, completedWord)` from `textBefore` (before the delimiter is appended).
         */
        fun extractCompletedWordAndPrev(textBefore: CharSequence): Pair<String?, String>? {
            val (_, prev, completed) = extractCompletedWordAndContext(textBefore) ?: return null
            return prev to completed
        }

        /**
         * Compact built-in English seed bigrams covering everyday phrasing and the highest-impact
         * glide-confusable pairs (will/well, our/or, in/on, had/he'd, to/go, you/too, there/their).
         */
        private val ENGLISH_SEED_BIGRAMS: Map<String, List<String>> = mapOf(
            "i" to listOf("will", "am", "have", "don't", "can't", "think", "was", "would", "need", "want", "know", "just"),
            "i'm" to listOf("not", "going", "just", "so", "in", "on", "here", "good", "sorry"),
            "i'll" to listOf("be", "let", "see", "get", "check", "send", "call", "do", "have"),
            "i've" to listOf("been", "got", "never", "had", "seen", "heard", "already"),
            "i'd" to listOf("like", "love", "rather", "be", "prefer"),
            "you" to listOf("are", "can", "have", "know", "want", "will", "need", "think", "do", "get"),
            "we" to listOf("are", "have", "will", "can", "were", "need", "should", "could", "all"),
            "they" to listOf("are", "were", "have", "will", "can", "all", "don't", "just"),
            "he" to listOf("was", "is", "had", "said", "will", "can", "would", "has"),
            "she" to listOf("was", "is", "had", "said", "will", "can", "would", "has"),
            "it" to listOf("is", "was", "will", "would", "can", "doesn't", "all", "out"),
            "it's" to listOf("a", "not", "the", "our", "going", "been", "so", "just", "good"),
            "that" to listOf("is", "was", "would", "will", "you", "it", "we", "i"),
            "that's" to listOf("a", "not", "why", "what", "good", "great", "so", "true"),
            "this" to listOf("is", "was", "will", "one", "time", "week", "year", "morning"),
            "there" to listOf("is", "are", "was", "were", "will", "should"),
            "what" to listOf("is", "are", "do", "you", "about", "a", "time", "if"),
            "how" to listOf("are", "do", "much", "many", "about", "to", "long", "is"),
            "where" to listOf("are", "is", "do", "did", "we", "you"),
            "when" to listOf("you", "we", "i", "it", "the", "they"),
            "who" to listOf("is", "are", "was", "will", "can", "knows"),
            "why" to listOf("not", "is", "are", "do", "did", "would"),
            "do" to listOf("you", "not", "it", "that", "this", "we", "they"),
            "did" to listOf("you", "not", "it", "that", "we", "they"),
            "don't" to listOf("know", "think", "want", "have", "worry", "forget", "need", "like"),
            "can" to listOf("you", "i", "we", "be", "do", "get", "make", "see"),
            "can't" to listOf("wait", "believe", "do", "get", "find", "see", "make", "be"),
            "will" to listOf("be", "have", "do", "get", "make", "see", "go", "not"),
            "won't" to listOf("be", "have", "work", "let", "do", "get"),
            "would" to listOf("be", "like", "have", "you", "not", "love", "make"),
            "could" to listOf("be", "you", "have", "not", "do", "get", "make"),
            "should" to listOf("be", "we", "i", "have", "not", "do", "get"),
            "have" to listOf("a", "to", "been", "you", "the", "our", "some", "any"),
            "has" to listOf("been", "a", "to", "the", "not"),
            "had" to listOf("a", "to", "been", "the", "no", "some"),
            "are" to listOf("you", "we", "they", "not", "the", "going", "in", "on"),
            "is" to listOf("a", "the", "not", "it", "that", "this", "there", "in", "on", "our"),
            "was" to listOf("a", "the", "not", "just", "in", "on", "going", "so"),
            "were" to listOf("you", "not", "in", "on", "the", "going", "all"),
            "be" to listOf("able", "there", "here", "the", "a", "good", "great", "in", "on"),
            "been" to listOf("a", "the", "to", "in", "on", "working", "thinking"),
            "going" to listOf("to", "on", "in", "out", "home", "back"),
            "want" to listOf("to", "a", "the", "you", "some", "it"),
            "need" to listOf("to", "a", "the", "some", "help", "more", "you"),
            "like" to listOf("to", "a", "the", "this", "that", "it", "you"),
            "love" to listOf("you", "to", "it", "this", "the", "that"),
            "think" to listOf("about", "that", "so", "it", "we", "i", "you"),
            "know" to listOf("what", "how", "if", "that", "where", "when", "you"),
            "see" to listOf("you", "if", "what", "the", "how", "it", "that"),
            "thank" to listOf("you", "goodness"),
            "thanks" to listOf("for", "so", "a", "again"),
            "please" to listOf("let", "send", "check", "don't", "help", "make"),
            "good" to listOf("morning", "night", "idea", "luck", "point", "job", "time", "news"),
            "great" to listOf("idea", "job", "time", "day", "work", "news"),
            "happy" to listOf("birthday", "to", "with", "new", "for"),
            "sorry" to listOf("for", "about", "to", "i", "about"),
            "in" to listOf("the", "a", "my", "our", "this", "case", "time", "front"),
            "on" to listOf("the", "my", "a", "this", "your", "our", "time", "top"),
            "at" to listOf("the", "all", "least", "home", "work", "this", "my", "our"),
            "to" to listOf("be", "the", "do", "get", "go", "have", "make", "see", "you", "my", "our"),
            "for" to listOf("the", "a", "you", "me", "my", "our", "this", "now", "sure"),
            "of" to listOf("the", "course", "a", "my", "our", "this", "all", "us", "them"),
            "with" to listOf("the", "a", "you", "me", "my", "our", "this", "that", "us"),
            "from" to listOf("the", "my", "our", "a", "here", "there", "now"),
            "by" to listOf("the", "now", "far", "tomorrow", "myself"),
            "about" to listOf("the", "it", "that", "this", "to", "you", "our"),
            "as" to listOf("well", "a", "soon", "much", "far", "long", "the"),
            "so" to listOf("much", "good", "far", "many", "long", "sorry", "that"),
            "very" to listOf("good", "much", "well", "nice", "cool", "important"),
            "pretty" to listOf("good", "much", "well", "sure", "cool", "fast"),
            "too" to listOf("much", "many", "bad", "late", "far", "long"),
            "not" to listOf("sure", "a", "the", "yet", "at", "really", "going", "only"),
            "if" to listOf("you", "we", "i", "it", "they", "there", "not", "possible"),
            "let" to listOf("me", "us", "you", "them", "it"),
            "let's" to listOf("go", "do", "see", "get", "make", "try", "talk"),
            "make" to listOf("sure", "a", "it", "the", "sense", "some"),
            "get" to listOf("a", "the", "to", "it", "some", "back", "ready", "out"),
            "just" to listOf("a", "in", "want", "wanted", "to", "got", "about", "like"),
            "all" to listOf("the", "of", "good", "right", "day", "our", "set"),
            "one" to listOf("of", "more", "thing", "day", "time"),
            "my" to listOf("phone", "name", "home", "house", "friend", "work", "family", "way"),
            "your" to listOf("time", "help", "name", "phone", "home", "message", "way"),
            "our" to listOf("team", "home", "house", "new", "best", "way", "time", "plan"),
            "their" to listOf("own", "home", "way", "time", "work", "team"),
            "and" to listOf("i", "the", "a", "we", "you", "then", "also", "our"),
            "or" to listOf("not", "something", "a", "the", "more", "less"),
            "but" to listOf("i", "it", "we", "the", "not", "also", "that"),
        )
    }

    private val unigrams = ConcurrentHashMap<String, Float>()
    private val bigrams = ConcurrentHashMap<String, ConcurrentHashMap<String, Float>>()
    private val bigramTotals = ConcurrentHashMap<String, Float>()
    private val trigrams = ConcurrentHashMap<String, ConcurrentHashMap<String, Float>>()
    private val trigramTotals = ConcurrentHashMap<String, Float>()
    private val displayCase = ConcurrentHashMap<String, String>()
    private val mutationLock = Any()

    @Volatile
    var bundledModel: BundledNgramModel = BundledNgramModel.Empty

    @Volatile
    var useBundledModel: Boolean = true

    data class StatsSnapshot(
        val lang: String,
        val unigramCount: Int,
        val bigramContextCount: Int,
        val bigramEdgeCount: Int,
        val trigramContextCount: Int,
        val trigramEdgeCount: Int,
        val bundledBigramContextCount: Int,
        val bundledTrigramContextCount: Int,
        val topUnigrams: List<Pair<String, Float>>,
        val topBigrams: List<Triple<String, String, Float>>,
        val topTrigrams: List<Triple<String, String, Float>>,
    )

    @Volatile
    private var dirty = false
    private var eventsSinceDecay = 0

    init {
        loadFromDisk()
    }

    private fun normalizeKey(word: String): String {
        return normalizeApostrophe(word.trim()).lowercase(locale)
    }

    /**
     * Records a committed word and optional preceding 1- or 2-word context with the given [weight].
     * Use weight `1.0f` for regular commits, `1.5f` for tapped completions, and `2.5f` for Smartbar corrections.
     */
    fun recordWord(
        rawWord: String,
        rawPrevWord: String? = null,
        weight: Float = 1.0f,
        rawPrevPrevWord: String? = null,
    ): Boolean {
        if (weight <= 0f || !isLearnableWord(rawWord)) return false
        val trimmed = normalizeApostrophe(rawWord.trim())
        val key = trimmed.lowercase(locale)
        val prevKey = rawPrevWord?.takeIf { isLearnableWord(it) }?.let { normalizeKey(it) }
        val prevPrevKey = rawPrevPrevWord?.takeIf { isLearnableWord(it) }?.let { normalizeKey(it) }

        synchronized(mutationLock) {
            val newUni = (unigrams[key] ?: 0f) + weight
            unigrams[key] = newUni

            // Preserve intentional capitalization (e.g. "Kellen", "I'll", "NASA"),
            // but don't overwrite a lowercase word just because it appeared at sentence start.
            if (trimmed != key) {
                val hasInternalCapOrApostropheI =
                    (trimmed == "I" || trimmed.startsWith("I'")) ||
                        trimmed.drop(1).any { it.isUpperCase() }
                if (hasInternalCapOrApostropheI || (!displayCase.containsKey(key) && newUni <= weight + 0.01f)) {
                    // Only store title-case for sentence-initial if never seen lowercase; cleared below if seen lowercase
                    if (hasInternalCapOrApostropheI) {
                        displayCase[key] = trimmed
                    }
                }
            } else {
                // Explicitly seen in lowercase -> remove any sentence-start TitleCase if not "I"
                if (key != "i" && !key.startsWith("i'")) {
                    displayCase.remove(key)
                }
            }

            if (prevKey != null && prevKey != key) {
                val followers = bigrams.getOrPut(prevKey) { ConcurrentHashMap() }
                val newBi = (followers[key] ?: 0f) + weight
                followers[key] = newBi
                bigramTotals[prevKey] = (bigramTotals[prevKey] ?: 0f) + weight
                if (followers.size > MAX_FOLLOWERS_PER_CONTEXT) {
                    trimFollowersLocked(prevKey, followers, bigramTotals, MAX_FOLLOWERS_PER_CONTEXT)
                }

                if (prevPrevKey != null) {
                    val triCtx = "$prevPrevKey $prevKey"
                    val triFollowers = trigrams.getOrPut(triCtx) { ConcurrentHashMap() }
                    triFollowers[key] = (triFollowers[key] ?: 0f) + weight
                    trigramTotals[triCtx] = (trigramTotals[triCtx] ?: 0f) + weight
                    if (triFollowers.size > MAX_TRIGRAM_FOLLOWERS) {
                        trimFollowersLocked(triCtx, triFollowers, trigramTotals, MAX_TRIGRAM_FOLLOWERS)
                    }
                }
            }

            eventsSinceDecay++
            if (
                eventsSinceDecay >= DECAY_TRIGGER_EVENTS ||
                unigrams.size > MAX_UNIGRAMS ||
                bigrams.size > MAX_BIGRAM_CONTEXTS ||
                trigrams.size > MAX_TRIGRAM_CONTEXTS
            ) {
                applyDecayAndPruneLocked()
                eventsSinceDecay = 0
            }
            dirty = true
        }
        return true
    }

    /**
     * Preserves canonical capitalization for words explicitly added to the user dictionary
     * (e.g. "Kellen") so next-word predictions render them properly.
     */
    fun rememberDisplayCase(rawWord: String) {
        val trimmed = normalizeApostrophe(rawWord.trim())
        if (!isLearnableWord(trimmed)) return
        val key = trimmed.lowercase(locale)
        if (trimmed != key) {
            synchronized(mutationLock) {
                displayCase[key] = trimmed
                dirty = true
            }
        }
    }

    /**
     * Reverts a recently recorded word (e.g. when the user immediately backspaces a mis-glided word
     * or replaces it with an alternate Smartbar candidate).
     */
    fun undoWord(
        rawWord: String,
        rawPrevWord: String? = null,
        weight: Float = 1.0f,
        rawPrevPrevWord: String? = null,
    ) {
        if (weight <= 0f || !isLearnableWord(rawWord)) return
        val key = normalizeKey(rawWord)
        val prevKey = rawPrevWord?.takeIf { isLearnableWord(it) }?.let { normalizeKey(it) }
        val prevPrevKey = rawPrevPrevWord?.takeIf { isLearnableWord(it) }?.let { normalizeKey(it) }

        synchronized(mutationLock) {
            val curUni = unigrams[key]
            if (curUni != null) {
                val next = curUni - weight
                if (next < MIN_KEEP_COUNT) unigrams.remove(key) else unigrams[key] = next
                dirty = true
            }
            if (prevKey != null) {
                val followers = bigrams[prevKey]
                val curBi = followers?.get(key)
                if (followers != null && curBi != null) {
                    val next = curBi - weight
                    val delta = curBi - next.coerceAtLeast(0f)
                    if (next < MIN_KEEP_COUNT) {
                        followers.remove(key)
                    } else {
                        followers[key] = next
                    }
                    if (followers.isEmpty()) {
                        bigrams.remove(prevKey)
                        bigramTotals.remove(prevKey)
                    } else {
                        bigramTotals[prevKey] = ((bigramTotals[prevKey] ?: 0f) - delta).coerceAtLeast(0f)
                    }
                    dirty = true
                }
                if (prevPrevKey != null) {
                    val triCtx = "$prevPrevKey $prevKey"
                    val triFollowers = trigrams[triCtx]
                    val curTri = triFollowers?.get(key)
                    if (triFollowers != null && curTri != null) {
                        val next = curTri - weight
                        val delta = curTri - next.coerceAtLeast(0f)
                        if (next < MIN_KEEP_COUNT) {
                            triFollowers.remove(key)
                        } else {
                            triFollowers[key] = next
                        }
                        if (triFollowers.isEmpty()) {
                            trigrams.remove(triCtx)
                            trigramTotals.remove(triCtx)
                        } else {
                            trigramTotals[triCtx] = ((trigramTotals[triCtx] ?: 0f) - delta).coerceAtLeast(0f)
                        }
                        dirty = true
                    }
                }
            }
        }
    }

    /**
     * Permanently removes a word from personal unigrams, bigrams, and trigrams (called when the
     * user removes a word from the dictionary via Smartbar long-press).
     */
    fun removeWord(rawWord: String) {
        val key = normalizeKey(rawWord)
        if (key.isEmpty()) return
        synchronized(mutationLock) {
            var changed = false
            if (unigrams.remove(key) != null) changed = true
            if (displayCase.remove(key) != null) changed = true
            if (bigrams.remove(key) != null) {
                bigramTotals.remove(key)
                changed = true
            }
            val emptyContexts = ArrayList<String>()
            for ((ctx, followers) in bigrams) {
                val removed = followers.remove(key)
                if (removed != null) {
                    changed = true
                    if (followers.isEmpty()) {
                        emptyContexts.add(ctx)
                    } else {
                        bigramTotals[ctx] = ((bigramTotals[ctx] ?: 0f) - removed).coerceAtLeast(0f)
                    }
                }
            }
            for (ctx in emptyContexts) {
                bigrams.remove(ctx)
                bigramTotals.remove(ctx)
            }

            val triCtxToRemove = ArrayList<String>()
            for ((ctx, followers) in trigrams) {
                val spaceIdx = ctx.indexOf(' ')
                val matchesCtx = spaceIdx > 0 &&
                    (ctx.substring(0, spaceIdx) == key || ctx.substring(spaceIdx + 1) == key)
                if (matchesCtx) {
                    triCtxToRemove.add(ctx)
                    changed = true
                } else {
                    val removed = followers.remove(key)
                    if (removed != null) {
                        changed = true
                        if (followers.isEmpty()) {
                            triCtxToRemove.add(ctx)
                        } else {
                            trigramTotals[ctx] = ((trigramTotals[ctx] ?: 0f) - removed).coerceAtLeast(0f)
                        }
                    }
                }
            }
            for (ctx in triCtxToRemove) {
                trigrams.remove(ctx)
                trigramTotals.remove(ctx)
            }
            if (changed) dirty = true
        }
    }

    /**
     * Additive log-likelihood boost from personal usage frequency of [word].
     */
    fun getUnigramBoost(word: String): Float {
        val count = unigrams[normalizeKey(word)] ?: return 0f
        if (count <= 0f) return 0f
        return min(PERSONAL_UNIGRAM_MAX_BOOST, PERSONAL_UNIGRAM_SCALE * ln(1f + count))
    }

    /**
     * Additive log-likelihood boost from personal + bundled/seed bigram transition `prevWord -> word`.
     */
    fun getBigramBoost(prevWord: String?, word: String): Float {
        if (prevWord.isNullOrBlank()) return 0f
        val prevKey = normalizeKey(prevWord)
        val wordKey = normalizeKey(word)

        var personalBoost = 0f
        val personalCount = bigrams[prevKey]?.get(wordKey) ?: 0f
        if (personalCount > 0f) {
            val total = bigramTotals[prevKey] ?: personalCount
            val condProb = personalCount / (total + 2.0f)
            val rawBoost = PERSONAL_BIGRAM_COUNT_SCALE * ln(1f + personalCount) +
                PERSONAL_BIGRAM_PROB_SCALE * condProb
            personalBoost = min(PERSONAL_BIGRAM_MAX_BOOST, rawBoost)
        }

        val bundled = if (useBundledModel) bundledModel else BundledNgramModel.Empty
        val bundledBoost = if (!bundled.isEmpty) {
            bundled.getBigramBoost(prevKey, wordKey)
        } else if (useBundledModel && lang == "en") {
            val seeds = ENGLISH_SEED_BIGRAMS[prevKey]
            if (seeds != null) {
                val idx = seeds.indexOf(wordKey)
                if (idx >= 0) {
                    val frac = if (seeds.size <= 1) 0f else idx.toFloat() / (seeds.size - 1).toFloat()
                    SEED_BIGRAM_TOP_BOOST - frac * (SEED_BIGRAM_TOP_BOOST - SEED_BIGRAM_MIN_BOOST)
                } else {
                    0f
                }
            } else {
                0f
            }
        } else {
            0f
        }
        return maxOf(personalBoost, bundledBoost)
    }

    /**
     * Additive log-likelihood boost from personal + bundled trigram transition
     * `(prevPrevWord, prevWord) -> word`.
     */
    fun getTrigramBoost(prevPrevWord: String?, prevWord: String?, word: String): Float {
        if (prevPrevWord.isNullOrBlank() || prevWord.isNullOrBlank()) return 0f
        val ppKey = normalizeKey(prevPrevWord)
        val pKey = normalizeKey(prevWord)
        val wordKey = normalizeKey(word)

        var personalBoost = 0f
        val triCtx = "$ppKey $pKey"
        val personalCount = trigrams[triCtx]?.get(wordKey) ?: 0f
        if (personalCount > 0f) {
            val total = trigramTotals[triCtx] ?: personalCount
            val condProb = personalCount / (total + 2.0f)
            val rawBoost = PERSONAL_TRIGRAM_COUNT_SCALE * ln(1f + personalCount) +
                PERSONAL_TRIGRAM_PROB_SCALE * condProb
            personalBoost = min(PERSONAL_TRIGRAM_MAX_BOOST, rawBoost)
        }

        val bundledBoost = if (useBundledModel) bundledModel.getTrigramBoost(ppKey, pKey, wordKey) else 0f
        return maxOf(personalBoost, bundledBoost)
    }

    /**
     * Combined personal + bundled unigram, bigram, and trigram log-likelihood boost.
     */
    fun getContextBoost(prevWord: String?, word: String, prevPrevWord: String? = null): Float {
        val total = getUnigramBoost(word) +
            getBigramBoost(prevWord, word) +
            getTrigramBoost(prevPrevWord, prevWord, word)
        return min(MAX_TOTAL_CONTEXT_BOOST, total)
    }

    /**
     * Predicts the most likely next words following `(prevPrevWord, prevWord)` for Smartbar
     * next-word suggestions.
     *
     * Priority hierarchy: personal trigrams -> personal bigrams -> bundled trigrams -> bundled bigrams.
     */
    fun predictNextWords(
        prevWord: String,
        maxCount: Int,
        canonicalFormatter: (String) -> String? = { it },
        prevPrevWord: String? = null,
    ): List<String> {
        if (maxCount <= 0 || prevWord.isBlank()) return emptyList()
        val prevKey = normalizeKey(prevWord)
        val prevPrevKey = prevPrevWord?.takeIf { it.isNotBlank() }?.let { normalizeKey(it) }
        val results = ArrayList<String>(maxCount)
        val seen = HashSet<String>(maxCount * 2)

        fun tryEmit(wordKey: String) {
            if (results.size >= maxCount) return
            if (!seen.add(wordKey)) return
            val formatted = displayCase[wordKey]
                ?: canonicalFormatter(wordKey)
                ?: return
            results.add(formatted)
        }

        // 1. Personal trigrams (highest specificity)
        if (prevPrevKey != null) {
            val personalTri = trigrams["$prevPrevKey $prevKey"]
            if (personalTri != null && personalTri.isNotEmpty()) {
                val ranked = personalTri.entries
                    .sortedByDescending { (w, triCount) ->
                        triCount + 0.15f * ln(1f + (unigrams[w] ?: 0f))
                    }
                for ((w, _) in ranked) {
                    if (results.size >= maxCount) break
                    tryEmit(w)
                }
            }
        }

        // 2. Personal bigrams
        if (results.size < maxCount) {
            val personalFollowers = bigrams[prevKey]
            if (personalFollowers != null && personalFollowers.isNotEmpty()) {
                val ranked = personalFollowers.entries
                    .sortedByDescending { (w, biCount) ->
                        biCount + 0.15f * ln(1f + (unigrams[w] ?: 0f))
                    }
                for ((w, _) in ranked) {
                    if (results.size >= maxCount) break
                    tryEmit(w)
                }
            }
        }

        val bundled = if (useBundledModel) bundledModel else BundledNgramModel.Empty
        // 3. Bundled trigrams (conversational phrases like "on my -> way", "let me -> know")
        if (results.size < maxCount && prevPrevKey != null && !bundled.isEmpty) {
            val bundledTri = bundled.getTrigramFollowers(prevPrevKey, prevKey)
            if (bundledTri != null) {
                for (w in bundledTri.words) {
                    if (results.size >= maxCount) break
                    tryEmit(w)
                }
            }
        }

        // 4. Bundled bigrams (or built-in English seed bigrams fallback)
        if (results.size < maxCount) {
            if (!bundled.isEmpty) {
                val bundledBi = bundled.getBigramFollowers(prevKey)
                if (bundledBi != null) {
                    for (w in bundledBi.words) {
                        if (results.size >= maxCount) break
                        tryEmit(w)
                    }
                }
            } else if (useBundledModel && lang == "en") {
                val seeds = ENGLISH_SEED_BIGRAMS[prevKey]
                if (seeds != null) {
                    for (seed in seeds) {
                        if (results.size >= maxCount) break
                        tryEmit(seed)
                    }
                }
            }
        }
        return results
    }

    fun unigramCount(word: String): Float = unigrams[normalizeKey(word)] ?: 0f

    fun bigramCount(prevWord: String, word: String): Float =
        bigrams[normalizeKey(prevWord)]?.get(normalizeKey(word)) ?: 0f

    fun trigramCount(prevPrevWord: String, prevWord: String, word: String): Float =
        trigrams["${normalizeKey(prevPrevWord)} ${normalizeKey(prevWord)}"]?.get(normalizeKey(word)) ?: 0f

    fun snapshotStats(topLimit: Int = 15): StatsSnapshot {
        val uniSnapshot = HashMap(unigrams)
        val biEdges = ArrayList<Triple<String, String, Float>>()
        var biEdgeCount = 0
        for ((ctx, followers) in bigrams) {
            for ((w, c) in followers) {
                biEdgeCount++
                biEdges.add(Triple(ctx, w, c))
            }
        }
        val triEdges = ArrayList<Triple<String, String, Float>>()
        var triEdgeCount = 0
        for ((ctx, followers) in trigrams) {
            for ((w, c) in followers) {
                triEdgeCount++
                triEdges.add(Triple(ctx, w, c))
            }
        }
        val topUni = uniSnapshot.entries
            .sortedByDescending { it.value }
            .take(topLimit)
            .map { (k, v) -> (displayCase[k] ?: k) to v }
        val topBi = biEdges
            .sortedByDescending { it.third }
            .take(topLimit)
            .map { (ctx, w, c) -> Triple(displayCase[ctx] ?: ctx, displayCase[w] ?: w, c) }
        val topTri = triEdges
            .sortedByDescending { it.third }
            .take(topLimit)
            .map { (ctx, w, c) -> Triple(ctx, displayCase[w] ?: w, c) }
        val bundled = bundledModel
        return StatsSnapshot(
            lang = lang,
            unigramCount = uniSnapshot.size,
            bigramContextCount = bigrams.size,
            bigramEdgeCount = biEdgeCount,
            trigramContextCount = trigrams.size,
            trigramEdgeCount = triEdgeCount,
            bundledBigramContextCount = bundled.bigramContextCount,
            bundledTrigramContextCount = bundled.trigramContextCount,
            topUnigrams = topUni,
            topBigrams = topBi,
            topTrigrams = topTri,
        )
    }

    fun clearAll() {
        synchronized(mutationLock) {
            unigrams.clear()
            bigrams.clear()
            bigramTotals.clear()
            trigrams.clear()
            trigramTotals.clear()
            displayCase.clear()
            eventsSinceDecay = 0
            dirty = true
        }
        saveToDiskIfDirty()
    }

    fun exportJson(): String {
        val snapshot = synchronized(mutationLock) {
            SerializedModel(
                version = 2,
                unigrams = HashMap(unigrams),
                bigrams = bigrams.mapValues { (_, v) -> HashMap(v) },
                trigrams = trigrams.mapValues { (_, v) -> HashMap(v) },
                displayCase = HashMap(displayCase),
            )
        }
        return json.encodeToString(snapshot)
    }

    private fun trimFollowersLocked(
        ctx: String,
        followers: ConcurrentHashMap<String, Float>,
        totals: ConcurrentHashMap<String, Float>,
        maxFollowers: Int,
    ) {
        val toRemove = followers.entries
            .sortedBy { it.value }
            .take(followers.size - maxFollowers)
        var removedSum = 0f
        for ((k, v) in toRemove) {
            followers.remove(k)
            removedSum += v
        }
        totals[ctx] = ((totals[ctx] ?: 0f) - removedSum).coerceAtLeast(0f)
    }

    private fun applyDecayAndPruneLocked() {
        val uniIter = unigrams.entries.iterator()
        while (uniIter.hasNext()) {
            val e = uniIter.next()
            val decayed = e.value * DECAY_FACTOR
            if (decayed < MIN_KEEP_COUNT) uniIter.remove() else e.setValue(decayed)
        }
        if (unigrams.size > MAX_UNIGRAMS) {
            val drop = unigrams.entries.sortedBy { it.value }.take(unigrams.size - MAX_UNIGRAMS)
            for ((k, _) in drop) unigrams.remove(k)
        }

        decayContextMapLocked(bigrams, bigramTotals, MAX_BIGRAM_CONTEXTS)
        decayContextMapLocked(trigrams, trigramTotals, MAX_TRIGRAM_CONTEXTS)
    }

    private fun decayContextMapLocked(
        map: ConcurrentHashMap<String, ConcurrentHashMap<String, Float>>,
        totals: ConcurrentHashMap<String, Float>,
        maxContexts: Int,
    ) {
        val ctxToRemove = ArrayList<String>()
        for ((ctx, followers) in map) {
            var newTotal = 0f
            val fIter = followers.entries.iterator()
            while (fIter.hasNext()) {
                val e = fIter.next()
                val decayed = e.value * DECAY_FACTOR
                if (decayed < MIN_KEEP_COUNT) {
                    fIter.remove()
                } else {
                    e.setValue(decayed)
                    newTotal += decayed
                }
            }
            if (followers.isEmpty()) {
                ctxToRemove.add(ctx)
            } else {
                totals[ctx] = newTotal
            }
        }
        for (ctx in ctxToRemove) {
            map.remove(ctx)
            totals.remove(ctx)
        }
        if (map.size > maxContexts) {
            val drop = totals.entries
                .sortedBy { it.value }
                .take(map.size - maxContexts)
            for ((ctx, _) in drop) {
                map.remove(ctx)
                totals.remove(ctx)
            }
        }
    }

    private fun loadFromDisk() {
        val file = storageFile ?: return
        if (!file.exists() || !file.isFile) return
        try {
            val parsed = json.decodeFromString<SerializedModel>(file.readText())
            synchronized(mutationLock) {
                unigrams.clear()
                bigrams.clear()
                bigramTotals.clear()
                trigrams.clear()
                trigramTotals.clear()
                displayCase.clear()
                for ((w, c) in parsed.unigrams) {
                    if (c >= MIN_KEEP_COUNT) unigrams[w] = c
                }
                loadContextMapLocked(parsed.bigrams, bigrams, bigramTotals)
                loadContextMapLocked(parsed.trigrams, trigrams, trigramTotals)
                displayCase.putAll(parsed.displayCase)
                dirty = false
            }
        } catch (_: Throwable) {
            // Corrupt file should never break typing; start clean and overwrite on next save
        }
    }

    private fun loadContextMapLocked(
        source: Map<String, Map<String, Float>>,
        target: ConcurrentHashMap<String, ConcurrentHashMap<String, Float>>,
        totals: ConcurrentHashMap<String, Float>,
    ) {
        for ((ctx, followers) in source) {
            val map = ConcurrentHashMap<String, Float>()
            var sum = 0f
            for ((f, c) in followers) {
                if (c >= MIN_KEEP_COUNT) {
                    map[f] = c
                    sum += c
                }
            }
            if (map.isNotEmpty()) {
                target[ctx] = map
                totals[ctx] = sum
            }
        }
    }

    /**
     * Atomically writes the current model to disk if modified since the last save.
     */
    fun saveToDiskIfDirty() {
        val file = storageFile ?: return
        if (!dirty) return
        val snapshot = synchronized(mutationLock) {
            if (!dirty) return
            dirty = false
            SerializedModel(
                version = 2,
                unigrams = HashMap(unigrams),
                bigrams = bigrams.mapValues { (_, v) -> HashMap(v) },
                trigrams = trigrams.mapValues { (_, v) -> HashMap(v) },
                displayCase = HashMap(displayCase),
            )
        }
        try {
            file.parentFile?.mkdirs()
            val tmp = File(file.parentFile, "${file.name}.tmp")
            tmp.writeText(json.encodeToString(snapshot))
            if (!tmp.renameTo(file)) {
                file.writeText(tmp.readText())
                tmp.delete()
            }
        } catch (_: Throwable) {
            dirty = true
        }
    }
}
