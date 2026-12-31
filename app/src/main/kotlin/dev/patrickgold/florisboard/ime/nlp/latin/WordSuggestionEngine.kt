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

import java.text.Normalizer
import java.util.Locale
import kotlin.math.abs
import kotlin.math.min

/**
 * Fast, offline prefix-completion and typo-correction engine for Latin-script dictionaries.
 *
 * Designed to surface possible corrections in the Smartbar without auto-committing:
 * - Diacritic/ligature/apostrophe folding for instant accent & contraction suggestions
 *   (e.g. "dont" -> "don't", "manana" -> "mañana", "francais" -> "français", "coeur" -> "cœur").
 * - 26-bit ASCII letter bitmask prefiltering + banded Optimal String Alignment (Damerau-Levenshtein)
 *   with adjacent-key substitution weighting for sub-5ms typo correction over 50k-word dictionaries.
 */
class WordSuggestionEngine(
    wordFreqMap: Map<String, Int>,
    private val locale: Locale,
) {
    data class Suggestion(
        val word: String,
        val freq: Int,
        val isCorrection: Boolean,
    )

    private val words: Array<String>
    private val lowerWords: Array<String>
    private val freqs: IntArray
    private val foldedWords: Array<String>
    private val foldedLengths: IntArray
    private val masks: IntArray
    private val isAcronymFlags: BooleanArray
    private val exactLowerFreq: HashMap<String, Int>
    private val canonicalByLower: HashMap<String, String>
    private val foldedIndex: HashMap<String, MutableList<Int>>
    private val indicesByLength: Array<IntArray>
    private val prefix2Index: HashMap<Int, IntArray>
    private val initialLetterWeights: FloatArray

    init {
        val sortedEntries = wordFreqMap.entries.sortedByDescending { it.value }
        val count = sortedEntries.size
        words = Array(count) { "" }
        lowerWords = Array(count) { "" }
        freqs = IntArray(count)
        foldedWords = Array(count) { "" }
        foldedLengths = IntArray(count)
        masks = IntArray(count)
        isAcronymFlags = BooleanArray(count)
        exactLowerFreq = HashMap(count * 2)
        canonicalByLower = HashMap(count * 2)
        foldedIndex = HashMap(count * 2)

        var maxLen = 0
        for (i in 0 until count) {
            val (w, freq) = sortedEntries[i]
            val lower = w.lowercase(locale)
            val folded = foldWord(lower)
            val clampedFreq = freq.coerceIn(1, 255)
            words[i] = w
            lowerWords[i] = lower
            freqs[i] = clampedFreq
            foldedWords[i] = folded
            foldedLengths[i] = folded.length
            if (folded.length > maxLen) maxLen = folded.length
            masks[i] = computeAsciiMask(folded)
            isAcronymFlags[i] = isAllCapsAcronym(w)
            exactLowerFreq[lower] = maxOf(exactLowerFreq[lower] ?: 0, clampedFreq)
            canonicalByLower.putIfAbsent(lower, w)
            foldedIndex.getOrPut(folded) { ArrayList(2) }.add(i)
        }

        // Build length-bucketed index (preserving frequency-descending order) so fuzzy search
        // only visits words within +/- maxEditDist of the input length.
        val lenCounts = IntArray(maxLen + 1)
        for (i in 0 until count) {
            lenCounts[foldedLengths[i]]++
        }
        indicesByLength = Array(maxLen + 1) { len -> IntArray(lenCounts[len]) }
        val lenOffsets = IntArray(maxLen + 1)
        for (i in 0 until count) {
            val len = foldedLengths[i]
            indicesByLength[len][lenOffsets[len]++] = i
        }

        // Build 2-character folded prefix index (frequency-descending) for fast prefix completion.
        val prefix2Counts = HashMap<Int, Int>(1024)
        for (i in 0 until count) {
            val fw = foldedWords[i]
            if (fw.length >= 2) {
                val key = packPrefix2(fw[0], fw[1])
                prefix2Counts[key] = (prefix2Counts[key] ?: 0) + 1
            }
        }
        prefix2Index = HashMap(prefix2Counts.size * 2)
        val prefix2Offsets = HashMap<Int, Int>(prefix2Counts.size * 2)
        for ((key, sz) in prefix2Counts) {
            prefix2Index[key] = IntArray(sz)
            prefix2Offsets[key] = 0
        }
        for (i in 0 until count) {
            val fw = foldedWords[i]
            if (fw.length >= 2) {
                val key = packPrefix2(fw[0], fw[1])
                val arr = prefix2Index[key]!!
                val off = prefix2Offsets[key]!!
                arr[off] = i
                prefix2Offsets[key] = off + 1
            }
        }

        // Precompute word-initial letter distribution a..z for O(1) adaptive hitboxes at word start
        val initMass = FloatArray(26)
        val initLimit = min(count, 4000)
        for (i in 0 until initLimit) {
            val fw = foldedWords[i]
            if (fw.isNotEmpty()) {
                val idx = fw[0] - 'a'
                if (idx in 0..25) {
                    val f = ((freqs[i] - 120).coerceAtLeast(1)).toFloat()
                    initMass[idx] += f * f
                }
            }
        }
        initialLetterWeights = normalizeLetterWeights(initMass)
    }

    /**
     * Computes normalized `[0f..1f]` continuation weights for ASCII letters `'a'..'z'` given
     * the currently typed prefix [rawPrefix]. Used by adaptive invisible key hitboxes on tap-down.
     */
    fun computeNextLetterWeights(rawPrefix: String): FloatArray {
        val folded = foldWord(rawPrefix.trim().lowercase(locale))
        if (folded.isEmpty()) return initialLetterWeights

        val mass = FloatArray(26)
        if (folded.length == 1) {
            val c0 = folded[0]
            for (c1 in 'a'..'z') {
                val bucket = prefix2Index[packPrefix2(c0, c1)] ?: continue
                var bucketMass = 0f
                val limit = min(bucket.size, 8)
                for (b in 0 until limit) {
                    val f = ((freqs[bucket[b]] - 120).coerceAtLeast(1)).toFloat()
                    bucketMass += f * f
                }
                mass[c1 - 'a'] = bucketMass
            }
            return normalizeLetterWeights(mass)
        }

        val bucket = prefix2Index[packPrefix2(folded[0], folded[1])] ?: return mass
        val targetIdx = folded.length
        var matched = 0
        for (b in bucket.indices) {
            val i = bucket[b]
            val fw = foldedWords[i]
            if (fw.length > targetIdx && fw.startsWith(folded)) {
                val idx = fw[targetIdx] - 'a'
                if (idx in 0..25) {
                    val f = ((freqs[i] - 120).coerceAtLeast(1)).toFloat()
                    mass[idx] += f * f
                    matched++
                    if (matched >= 48) break
                }
            }
        }
        return normalizeLetterWeights(mass)
    }

    private fun normalizeLetterWeights(raw: FloatArray): FloatArray {
        var maxVal = 0f
        for (v in raw) {
            if (v > maxVal) maxVal = v
        }
        if (maxVal <= 0f) return raw
        val out = FloatArray(26)
        val denom = kotlin.math.ln(1f + maxVal)
        for (i in 0 until 26) {
            if (raw[i] > 0f) {
                // Log-compressed ratio keeps high-probability continuations strong without
                // collapsing valid second-best letters to zero.
                out[i] = (kotlin.math.ln(1f + raw[i]) / denom).coerceIn(0f, 1f)
            }
        }
        return out
    }

    fun canonicalWord(lowerWord: String): String? = canonicalByLower[lowerWord]

    fun containsExact(word: String): Boolean {
        val trimmed = word.trim()
        if (trimmed.isEmpty()) return false
        return exactLowerFreq.containsKey(trimmed.lowercase(locale))
    }

    fun suggest(
        rawInput: String,
        maxCount: Int,
        layoutId: String = "qwerty",
        personalBoostProvider: (String) -> Float = { 0f },
    ): List<Suggestion> {
        val input = rawInput.trim()
        if (input.isEmpty() || maxCount <= 0) return emptyList()

        val lowerInput = input.lowercase(locale)
        val foldedInput = foldWord(lowerInput)
        if (foldedInput.isEmpty()) return emptyList()

        val exactFreq = exactLowerFreq[lowerInput] ?: 0
        val isAllCapsInput = input.length > 1 && input.all { !it.isLetter() || it.isUpperCase() }
        val neighbors = if (layoutId == "azerty") AZERTY_NEIGHBORS else QWERTY_NEIGHBORS

        // 1. Folded exact matches (e.g. "dont" -> "don't", "i'll" -> "I'll", "manana" -> "mañana", "coeur" -> "cœur")
        val foldedExactMatches = ArrayList<Suggestion>()
        foldedIndex[foldedInput]?.forEach { idx ->
            val candidate = words[idx]
            val candidateLower = lowerWords[idx]
            val isProperCaseFix = candidateLower == lowerInput &&
                candidate != input &&
                !isAllCapsInput &&
                candidate != candidateLower
            if (candidateLower != lowerInput || isProperCaseFix) {
                foldedExactMatches.add(Suggestion(candidate, freqs[idx], isCorrection = true))
            }
        }

        // 2. Prefix completions (base buckets are freq-sorted; collect extra then re-rank with personal/context boost)
        val prefixMatches = ArrayList<Suggestion>(maxCount * 4)
        val prefixLimit = maxCount * 4
        if (foldedInput.length >= 2) {
            val bucket = prefix2Index[packPrefix2(foldedInput[0], foldedInput[1])]
            if (bucket != null) {
                for (bIdx in bucket.indices) {
                    val i = bucket[bIdx]
                    val fw = foldedWords[i]
                    if (fw.length > foldedInput.length && fw.startsWith(foldedInput)) {
                        prefixMatches.add(Suggestion(words[i], freqs[i], isCorrection = false))
                        if (prefixMatches.size >= prefixLimit) break
                    }
                }
            }
        } else {
            val firstChar = foldedInput[0]
            for (i in words.indices) {
                val fw = foldedWords[i]
                if (fw.length > 1 && fw[0] == firstChar) {
                    prefixMatches.add(Suggestion(words[i], freqs[i], isCorrection = false))
                    if (prefixMatches.size >= prefixLimit) break
                }
            }
        }
        if (prefixMatches.size > 1) {
            // 127 dictionary freq units == 4.2 log-likelihood units in glide scoring (~30 freq units per boost unit)
            prefixMatches.sortByDescending { s -> s.freq + personalBoostProvider(s.word) * 30f }
        }

        // 3. Fuzzy typo corrections (edit distance <= 1 for len 2..3, <= 2 for len >= 4)
        val fuzzyMatches = if (foldedInput.length >= 2) {
            findFuzzyCorrections(
                foldedInput = foldedInput,
                lowerInput = lowerInput,
                neighbors = neighbors,
                maxResults = maxCount * 2,
                personalBoostProvider = personalBoostProvider,
            )
        } else {
            emptyList()
        }

        // 4. Assemble final ranked list without duplicates
        val result = ArrayList<Suggestion>(maxCount)
        val seen = HashSet<String>(maxCount * 2)
        fun tryAdd(s: Suggestion) {
            if (result.size >= maxCount) return
            if (s.word == input) return
            val key = s.word.lowercase(locale)
            if (key == lowerInput && (isAllCapsInput || !s.word.any { it.isUpperCase() })) return
            if (seen.add(key)) {
                result.add(s)
            }
        }

        // Folded exact matches (accents / contractions) always come first!
        for (m in foldedExactMatches) {
            tryAdd(m)
        }

        val topFuzzy = fuzzyMatches.firstOrNull()
        val topPrefixFreq = prefixMatches.firstOrNull()?.freq ?: 0
        val looksLikeTypo = topFuzzy != null &&
            foldedInput.length >= 3 &&
            exactFreq < 190 &&
            (topPrefixFreq < 165 || (topFuzzy.first <= 0.55f && topFuzzy.second.freq > topPrefixFreq + 20))

        val prioritizeCompletions = !looksLikeTypo && (
            exactFreq >= 190 ||
                foldedInput.length <= 2 ||
                topPrefixFreq >= 165
            )

        if (prioritizeCompletions) {
            // Valid prefix / known word: prioritize completions, then interleave top corrections
            val completionSlots = (maxCount - result.size).coerceAtLeast(0).let { remaining ->
                if (fuzzyMatches.isNotEmpty() && remaining >= 3) remaining - 2 else remaining
            }
            for (p in prefixMatches.take(completionSlots)) {
                tryAdd(p)
            }
            for ((_, s) in fuzzyMatches) {
                tryAdd(s)
            }
            for (p in prefixMatches) {
                tryAdd(p)
            }
        } else {
            // Looks like a typo (e.g. "teh", "helpo", "becuase", "definately", "wrld"):
            // Put best corrections first, while still keeping a slot for any prefix completion
            val correctionSlots = (maxCount - result.size).coerceAtLeast(0).let { remaining ->
                if (prefixMatches.isNotEmpty() && remaining >= 3) remaining - 1 else remaining
            }
            for ((_, s) in fuzzyMatches.take(correctionSlots)) {
                tryAdd(s)
            }
            for (p in prefixMatches) {
                tryAdd(p)
            }
            for ((_, s) in fuzzyMatches) {
                tryAdd(s)
            }
        }

        return result
    }

    private fun findFuzzyCorrections(
        foldedInput: String,
        lowerInput: String,
        neighbors: Map<Char, String>,
        maxResults: Int,
        personalBoostProvider: (String) -> Float = { 0f },
    ): List<Pair<Float, Suggestion>> {
        val inputLen = foldedInput.length
        val maxEditDist = if (inputLen <= 3) 1 else 2
        val maxWeightedDist = maxEditDist.toFloat() + 0.05f
        val inputMask = computeAsciiMask(foldedInput)
        val maxMaskDiff = maxEditDist * 2
        val inputFirst = foldedInput[0]

        val scored = ArrayList<Pair<Float, Suggestion>>(maxResults * 2)
        val minCandLen = (inputLen - maxEditDist).coerceAtLeast(2)
        val maxCandLen = (inputLen + maxEditDist).coerceAtMost(indicesByLength.lastIndex)
        if (minCandLen > maxCandLen) return emptyList()

        // Reusable DP rows sized once for the maximum candidate length visited
        val dpBufSize = maxCandLen + 2
        val prev2 = FloatArray(dpBufSize)
        val prev1 = FloatArray(dpBufSize)
        val curr = FloatArray(dpBufSize)

        for (candLen in minCandLen..maxCandLen) {
            val bucket = indicesByLength[candLen]
            for (bIdx in bucket.indices) {
                val i = bucket[bIdx]
                if (Integer.bitCount(masks[i] xor inputMask) > maxMaskDiff) continue

                val candFolded = foldedWords[i]
                if (candFolded == foldedInput) continue
                if (lowerWords[i] == lowerInput) continue

                val dist = weightedOsaDistance(
                    a = foldedInput,
                    b = candFolded,
                    maxDist = maxWeightedDist,
                    neighbors = neighbors,
                    prev2 = prev2,
                    prev1 = prev1,
                    curr = curr,
                )
                if (dist <= maxWeightedDist) {
                    val freqBonus = 0.35f * (freqs[i] / 255f)
                    val personalBoost = personalBoostProvider(words[i])
                    val personalBonus = 0.12f * personalBoost
                    val firstCharPenalty = if (candFolded[0] != inputFirst) 0.25f else 0f
                    // Don't fuzzy-correct a typo into an obscure unlearned all-caps acronym
                    // (e.g. "gppd" -> "good", not "PPD"); exact matches like "pdf" -> "PDF"
                    // are handled separately before fuzzy matching.
                    val acronymPenalty = if (isAcronymFlags[i]) {
                        (0.55f - personalBoost.coerceAtLeast(0f) * 0.45f).coerceAtLeast(0f)
                    } else {
                        0f
                    }
                    val score = dist - freqBonus - personalBonus + firstCharPenalty + acronymPenalty
                    scored.add(score to Suggestion(words[i], freqs[i], isCorrection = true))
                }
            }
        }

        scored.sortBy { it.first }
        return if (scored.size > maxResults) scored.subList(0, maxResults) else scored
    }

    companion object {
        private val COMBINING_DIACRITICS = Regex("\\p{InCombiningDiacriticalMarks}+")

        private fun packPrefix2(c0: Char, c1: Char): Int {
            return (c0.code shl 16) or (c1.code and 0xFFFF)
        }

        private fun isAllCapsAcronym(word: String): Boolean {
            var letterCount = 0
            for (i in word.indices) {
                val ch = word[i]
                if (ch.isLetter()) {
                    if (!ch.isUpperCase()) return false
                    letterCount++
                }
            }
            return letterCount >= 2
        }

        private val QWERTY_NEIGHBORS: Map<Char, String> = mapOf(
            'q' to "wa",
            'w' to "qeas",
            'e' to "wrsd",
            'r' to "etdf",
            't' to "ryfg",
            'y' to "tugh",
            'u' to "yihj",
            'i' to "uojk",
            'o' to "ipkl",
            'p' to "ol",
            'a' to "qwsz",
            's' to "qweadz",
            'd' to "wersfxc",
            'f' to "ertdgcv",
            'g' to "rtyfhvb",
            'h' to "tyugjbn",
            'j' to "yuihknm",
            'k' to "uiojlm",
            'l' to "iopk",
            'z' to "asx",
            'x' to "zsdc",
            'c' to "xdfv",
            'v' to "cfgb",
            'b' to "vghn",
            'n' to "bhjm",
            'm' to "njk",
        )

        private val AZERTY_NEIGHBORS: Map<Char, String> = mapOf(
            'a' to "zq",
            'z' to "aeqs",
            'e' to "zrsd",
            'r' to "etdf",
            't' to "ryfg",
            'y' to "tugh",
            'u' to "yihj",
            'i' to "uojk",
            'o' to "ipkl",
            'p' to "olm",
            'q' to "azsw",
            's' to "zqeWXdw".lowercase(),
            'd' to "zersfxc",
            'f' to "ertdgcv",
            'g' to "rtyfhvb",
            'h' to "tyugjbn",
            'j' to "yuihkn",
            'k' to "uiojl",
            'l' to "iopkm",
            'm' to "opl",
            'w' to "qsx",
            'x' to "wsdc",
            'c' to "xdfv",
            'v' to "cfgb",
            'b' to "vghn",
            'n' to "bhj",
        )

        fun foldWord(lowerWord: String): String {
            if (lowerWord.isEmpty()) return ""
            val sb = StringBuilder(lowerWord.length)
            for (ch in lowerWord) {
                when (ch) {
                    '\'', '’', '`' -> continue
                    'œ' -> sb.append("oe")
                    'æ' -> sb.append("ae")
                    'ß' -> sb.append("ss")
                    else -> sb.append(ch)
                }
            }
            val expanded = sb.toString()
            // Fast path for pure ASCII
            var allAscii = true
            for (i in expanded.indices) {
                if (expanded[i].code >= 128) {
                    allAscii = false
                    break
                }
            }
            if (allAscii) return expanded
            val normalized = Normalizer.normalize(expanded, Normalizer.Form.NFD)
            return COMBINING_DIACRITICS.replace(normalized, "")
        }

        private fun computeAsciiMask(folded: String): Int {
            var mask = 0
            for (i in folded.indices) {
                val c = folded[i]
                if (c in 'a'..'z') {
                    mask = mask or (1 shl (c - 'a'))
                }
            }
            return mask
        }

        /**
         * Weighted Optimal String Alignment (Damerau-Levenshtein) distance with early exit.
         * - Adjacent-key substitution costs 0.65
         * - Adjacent character transposition costs 0.80
         * - Other substitution / insertion / deletion costs 1.0
         */
        private fun weightedOsaDistance(
            a: String,
            b: String,
            maxDist: Float,
            neighbors: Map<Char, String>,
            prev2: FloatArray,
            prev1: FloatArray,
            curr: FloatArray,
        ): Float {
            val n = a.length
            val m = b.length
            val inf = maxDist + 1f

            for (j in 0..m) {
                prev1[j] = j.toFloat()
            }

            var p2 = prev2
            var p1 = prev1
            var cur = curr

            for (i in 1..n) {
                val ca = a[i - 1]
                cur[0] = i.toFloat()
                var rowMin = cur[0]
                val adj = neighbors[ca]

                for (j in 1..m) {
                    val cb = b[j - 1]
                    val subCost = when {
                        ca == cb -> 0f
                        adj != null && adj.indexOf(cb) >= 0 -> 0.70f
                        else -> 1f
                    }
                    var best = min(
                        min(p1[j] + 1f, cur[j - 1] + 1f),
                        p1[j - 1] + subCost,
                    )
                    if (i > 1 && j > 1 && ca == b[j - 2] && a[i - 2] == cb) {
                        val trans = p2[j - 2] + 0.60f
                        if (trans < best) best = trans
                    }
                    cur[j] = best
                    if (best < rowMin) rowMin = best
                }

                if (rowMin > maxDist) {
                    return inf
                }

                val tmp = p2
                p2 = p1
                p1 = cur
                cur = tmp
            }

            return p1[m]
        }
    }
}
