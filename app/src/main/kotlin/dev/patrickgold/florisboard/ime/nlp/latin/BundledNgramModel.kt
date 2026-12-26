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

import java.io.BufferedReader
import java.io.Reader

/**
 * Compact, immutable, read-only bundled bigram and trigram model loaded once per language
 * (e.g. from `assets/ime/dict/en_ngrams.txt`).
 *
 * Uses interned lowercase word strings and flat parallel arrays (`FollowerList`) per context
 * so ~65,000 n-gram edges occupy only ~2 MB RAM and serve lock-free O(1) lookups (~15-30 ns)
 * for both glide typing disambiguation and Smartbar next-word predictions.
 */
class BundledNgramModel private constructor(
    private val bigrams: HashMap<String, FollowerList>,
    private val trigrams: HashMap<String, FollowerList>,
) {
    /**
     * Followers sorted descending by score (`words[0]` is strongest).
     * Because lists are capped at 12 entries, linear scan stays in a single cache line and
     * avoids nested HashMap allocation overhead.
     */
    class FollowerList(
        val words: Array<String>,
        val boosts: FloatArray,
    ) {
        fun boostFor(wordLower: String): Float {
            val w = words
            for (i in w.indices) {
                if (w[i] == wordLower) return boosts[i]
            }
            return 0f
        }
    }

    val isEmpty: Boolean
        get() = bigrams.isEmpty() && trigrams.isEmpty()

    val bigramContextCount: Int
        get() = bigrams.size

    val trigramContextCount: Int
        get() = trigrams.size

    fun getBigramBoost(prevLower: String, candidateLower: String): Float {
        return bigrams[prevLower]?.boostFor(candidateLower) ?: 0f
    }

    fun getTrigramBoost(prevPrevLower: String, prevLower: String, candidateLower: String): Float {
        if (trigrams.isEmpty()) return 0f
        val list = trigrams["$prevPrevLower $prevLower"] ?: return 0f
        return list.boostFor(candidateLower)
    }

    fun getBigramFollowers(prevLower: String): FollowerList? = bigrams[prevLower]

    fun getTrigramFollowers(prevPrevLower: String, prevLower: String): FollowerList? {
        if (trigrams.isEmpty()) return null
        return trigrams["$prevPrevLower $prevLower"]
    }

    companion object {
        // Modest log-likelihood bounds so bundled n-grams cleanly break geometric ties
        // (e.g. "more than" vs "then", "in our" vs "or", "going to" vs "go") without ever
        // overriding a clearly distinct swipe.
        private const val BUNDLED_BIGRAM_MIN_BOOST = 0.15f
        private const val BUNDLED_BIGRAM_RANGE = 0.90f // max = 1.05f

        private const val BUNDLED_TRIGRAM_MIN_BOOST = 0.20f
        private const val BUNDLED_TRIGRAM_RANGE = 0.75f // max = 0.95f

        val Empty = BundledNgramModel(HashMap(0), HashMap(0))

        fun parse(reader: Reader): BundledNgramModel {
            val buffered = if (reader is BufferedReader) reader else BufferedReader(reader, 16 * 1024)
            val bigrams = HashMap<String, FollowerList>(12_000)
            val trigrams = HashMap<String, FollowerList>(512)
            val stringPool = HashMap<String, String>(16_384)

            fun intern(s: String): String = stringPool.getOrPut(s) { s }

            buffered.forEachLine { rawLine ->
                if (rawLine.isEmpty() || rawLine[0] == '#') return@forEachLine
                val tab1 = rawLine.indexOf('\t')
                if (tab1 != 1) return@forEachLine
                val kind = rawLine[0]
                if (kind != 'B' && kind != 'T') return@forEachLine
                val tab2 = rawLine.indexOf('\t', tab1 + 1)
                if (tab2 < 0 || tab2 + 1 >= rawLine.length) return@forEachLine

                val ctx = rawLine.substring(tab1 + 1, tab2)
                val payload = rawLine.substring(tab2 + 1)
                val followers = parseFollowers(
                    payload = payload,
                    minBoost = if (kind == 'B') BUNDLED_BIGRAM_MIN_BOOST else BUNDLED_TRIGRAM_MIN_BOOST,
                    range = if (kind == 'B') BUNDLED_BIGRAM_RANGE else BUNDLED_TRIGRAM_RANGE,
                    intern = ::intern,
                ) ?: return@forEachLine

                if (kind == 'B') {
                    bigrams[intern(ctx)] = followers
                } else {
                    trigrams[ctx] = followers
                }
            }
            return BundledNgramModel(bigrams, trigrams)
        }

        private fun parseFollowers(
            payload: String,
            minBoost: Float,
            range: Float,
            intern: (String) -> String,
        ): FollowerList? {
            // Count commas first to size tight arrays with zero intermediate List allocations
            var entryCount = 1
            for (i in payload.indices) {
                if (payload[i] == ',') entryCount++
            }
            val words = Array(entryCount) { "" }
            val boosts = FloatArray(entryCount)
            var outIdx = 0
            var start = 0
            val len = payload.length
            while (start < len) {
                var end = payload.indexOf(',', start)
                if (end < 0) end = len
                val colon = payload.indexOf(':', start)
                if (colon > start && colon < end) {
                    val word = intern(payload.substring(start, colon))
                    val q = parsePositiveInt(payload, colon + 1, end).coerceIn(1, 100)
                    words[outIdx] = word
                    boosts[outIdx] = minBoost + range * (q / 100f)
                    outIdx++
                }
                start = end + 1
            }
            if (outIdx == 0) return null
            return if (outIdx == entryCount) {
                FollowerList(words, boosts)
            } else {
                FollowerList(Array(outIdx) { words[it] }, boosts.copyOf(outIdx))
            }
        }

        private fun parsePositiveInt(s: String, start: Int, end: Int): Int {
            var v = 0
            for (i in start until end) {
                val d = s[i] - '0'
                if (d in 0..9) v = v * 10 + d
            }
            return v
        }
    }
}
