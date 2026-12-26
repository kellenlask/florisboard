/*
 * Copyright (C) 2025-2026 The FlorisBoard Contributors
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

package dev.patrickgold.florisboard.ime.text.gestures

import android.content.Context
import androidx.collection.LruCache
import androidx.collection.SparseArrayCompat
import androidx.collection.set
import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.nlpManager
import java.text.Normalizer
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Classifies gestures by comparing them with an "ideal gesture".
 *
 * Check out Étienne Desticourt's excellent write up at https://github.com/AnySoftKeyboard/AnySoftKeyboard/pull/1870
 */
class StatisticalGlideTypingClassifier(
    private val wordProvider: (Subtype) -> List<String>,
    private val frequencyProvider: (Subtype, String) -> Double,
) : GlideTypingClassifier {

    constructor(context: Context) : this(
        wordProvider = { subtype ->
            val nlp by context.nlpManager()
            nlp.getListOfWords(subtype)
        },
        frequencyProvider = { subtype, word ->
            val nlp by context.nlpManager()
            nlp.getFrequencyForWord(subtype, word)
        },
    )

    private val gesture = Gesture()
    private var keysByCharacter: SparseArrayCompat<GlideKey> = SparseArrayCompat()
    private var words: List<String> = emptyList()
    private var keys: ArrayList<GlideKey> = arrayListOf()
    private lateinit var pruner: Pruner
    private var wordDataSubtype: Subtype? = null
    private var layoutSubtype: Subtype? = null
    private var currentSubtype: Subtype? = null
    val ready: Boolean
        get() = currentSubtype == layoutSubtype && wordDataSubtype == layoutSubtype && wordDataSubtype != null && keys.isNotEmpty()
    private val prunerCache = LruCache<Subtype, Pruner>(PRUNER_CACHE_SIZE)

    /**
     * The minimum distance between points to be added to a gesture.
     */
    private var distanceThresholdSquared = 0f

    companion object {
        /**
         * Describes the allowed length variance in a gesture. If a gesture is too long or too short, it is immediately
         * discarded to save cycles.
         */
        private const val PRUNING_LENGTH_THRESHOLD = 8.42

        /**
         * Number of closest start/end keys to consider during extremity pruning.
         */
        private const val EXTREMITY_NEIGHBOR_COUNT = 3

        /**
         * Describes the number of points to sample a gesture at, i.e. the resolution.
         */
        private const val SAMPLING_POINTS: Int = 200

        /**
         * Standard deviation of the distribution of distances between the shapes of two gestures
         * representing the same word. It's expressed for normalized gestures and is therefore
         * independent of the keyboard or key size.
         */
        private const val SHAPE_STD = 22.08f

        /**
         * Standard deviation of the distribution of distances between the locations of two gestures
         * representing the same word. It's expressed as a factor of key radius as it's applied to
         * un-normalized gestures and is therefore dependent on the size of the keys/keyboard.
         */
        private const val LOCATION_STD = 0.5109f

        /**
         * This is a very small cache that caches suggestions, so that they aren't recalculated e.g when releasing
         * a pointer when the suggestions were already calculated. Avoids a lot of micro pauses.
         */
        private const val SUGGESTION_CACHE_SIZE = 5

        /**
         * For multiple subtypes, the pruner is cached.
         */
        private const val PRUNER_CACHE_SIZE = 5

        private val EmptyIntArray = IntArray(0)

        /**
         * Resolves a character from a dictionary word to one or more base key codes present on the active layout.
         *
         * - Directly matches keys present on the layout (e.g., `a`-`z`, or `ñ` on the Spanish layout).
         * - Expands French/Latin ligatures (`œ` -> `o`, `e`; `æ` -> `a`, `e`).
         * - Normalizes accented letters via Unicode NFD (`á` -> `a`, `é` -> `e`, `ç` -> `c`, etc.).
         * - Skips internal punctuation like apostrophes (`don't`, `c'est`, `aujourd'hui`) if not directly mapped.
         */
        internal fun resolveKeyCodesForChar(
            c: Char,
            keysByCharacter: SparseArrayCompat<GlideKey>,
        ): IntArray {
            val lc = c.lowercaseChar()
            if (keysByCharacter.indexOfKey(lc.code) >= 0) {
                return intArrayOf(lc.code)
            }
            when (lc) {
                'œ' -> {
                    val oCode = 'o'.code
                    val eCode = 'e'.code
                    if (keysByCharacter.indexOfKey(oCode) >= 0 && keysByCharacter.indexOfKey(eCode) >= 0) {
                        return intArrayOf(oCode, eCode)
                    }
                }
                'æ' -> {
                    val aCode = 'a'.code
                    val eCode = 'e'.code
                    if (keysByCharacter.indexOfKey(aCode) >= 0 && keysByCharacter.indexOfKey(eCode) >= 0) {
                        return intArrayOf(aCode, eCode)
                    }
                }
            }
            val normalized = Normalizer.normalize(lc.toString(), Normalizer.Form.NFD)
            if (normalized.isNotEmpty()) {
                val baseCode = normalized[0].lowercaseChar().code
                if (keysByCharacter.indexOfKey(baseCode) >= 0) {
                    return intArrayOf(baseCode)
                }
            }
            return EmptyIntArray
        }
    }

    override fun addGesturePoint(position: GlideTypingGesture.Detector.Position) {
        if (!gesture.isEmpty) {
            val dx = gesture.getLastX() - position.x
            val dy = gesture.getLastY() - position.y

            if (dx * dx + dy * dy > distanceThresholdSquared) {
                gesture.addPoint(position.x, position.y)
            }
        } else {
            gesture.addPoint(position.x, position.y)
        }
    }

    override fun setLayout(keys: List<GlideKey>, subtype: Subtype) {
        if (keys.isEmpty()) return
        setWordData(subtype)
        // Stop duplicate calls
        if (layoutSubtype == subtype && this.keys == keys) {
            return
        }

        // If only layout changed but not subtype
        val layoutChanged = layoutSubtype == subtype

        keysByCharacter.clear()
        this.keys.clear()
        keys.forEach {
            keysByCharacter[it.code] = it
            this.keys.add(it)
        }
        layoutSubtype = subtype
        val threshold = keys.first().width / 4f
        distanceThresholdSquared = threshold * threshold

        if ((wordDataSubtype == layoutSubtype) || layoutChanged) {
            initializePruner(layoutChanged)
        }
    }

    override fun setWordData(subtype: Subtype) {
        val fetchedWords = wordProvider(subtype)
        if (wordDataSubtype == subtype && this.words.isNotEmpty()) {
            return
        }
        if (fetchedWords.isEmpty()) {
            return
        }

        val wordsUpdated = this.words.size != fetchedWords.size
        this.words = fetchedWords
        this.wordDataSubtype = subtype
        if (wordDataSubtype == layoutSubtype && this.keys.isNotEmpty()) {
            initializePruner(wordsUpdated)
        }
    }

    /**
     * Exists because Pruner requires both word data and layout to be initialized,
     * however we don't know what order they're initialized in.
     */
    private fun initializePruner(invalidateCache: Boolean) {
        val currentSubtype = this.layoutSubtype ?: return
        val cached = when {
            invalidateCache -> null
            else -> prunerCache.get(currentSubtype)
        }
        if (cached == null) {
            this.pruner = Pruner(PRUNING_LENGTH_THRESHOLD, this.words, keysByCharacter)
            prunerCache.put(currentSubtype, this.pruner)
        } else {
            this.pruner = cached
        }
        this.currentSubtype = currentSubtype
    }

    override fun initGestureFromPointerData(pointerData: GlideTypingGesture.Detector.PointerData) {
        for (position in pointerData.positions) {
            addGesturePoint(position)
        }
    }

    private val lruSuggestionCache = LruCache<Pair<Gesture, Int>, List<String>>(SUGGESTION_CACHE_SIZE)
    override fun getSuggestions(maxSuggestionCount: Int, gestureCompleted: Boolean): List<String> {
        if (!ready || gesture.isEmpty) return emptyList()
        return when (val cached = lruSuggestionCache.get(Pair(this.gesture, maxSuggestionCount))) {
            null -> {
                val suggestions = unCachedGetSuggestions(maxSuggestionCount)
                lruSuggestionCache.put(Pair(this.gesture.clone(), maxSuggestionCount), suggestions)
                suggestions
            }
            else -> cached
        }
    }

    private fun unCachedGetSuggestions(maxSuggestionCount: Int): List<String> {
        val candidates = arrayListOf<String>()
        val candidateWeights = arrayListOf<Float>()
        val key = keys.firstOrNull() ?: return listOf()
        val subtype = currentSubtype ?: return listOf()
        val radius = min(key.height, key.width)
        var remainingWords = pruner.pruneByExtremities(gesture, this.keys)
        val userGesture = gesture.resample(SAMPLING_POINTS)
        val normalizedUserGesture: Gesture = userGesture.normalizeByBoxSide()
        remainingWords = pruner.pruneByLength(gesture, remainingWords, keysByCharacter, keys)

        for (i in remainingWords.indices) {
            val word = remainingWords[i]
            val idealGestures = pruner.getIdealGestures(word, keysByCharacter)

            for (idealGesture in idealGestures) {
                val wordGesture = idealGesture.resample(SAMPLING_POINTS)
                val normalizedGesture: Gesture = wordGesture.normalizeByBoxSide()
                val shapeDistance = calcShapeDistance(normalizedGesture, normalizedUserGesture)
                val locationDistance = calcLocationDistance(wordGesture, userGesture)
                val shapeProbability = calcGaussianProbability(shapeDistance, 0.0f, SHAPE_STD)
                val locationProbability = calcGaussianProbability(locationDistance, 0.0f, LOCATION_STD * radius)
                val frequency = 255f * frequencyProvider(subtype, word).toFloat()
                val prod = shapeProbability * locationProbability * frequency
                if (prod <= 0f) continue
                val confidence = 1.0f / prod

                var candidateDistanceSortedIndex = 0
                var duplicateIndex = Int.MAX_VALUE

                while (candidateDistanceSortedIndex < candidateWeights.size
                    && candidateWeights[candidateDistanceSortedIndex] <= confidence
                ) {
                    if (candidates[candidateDistanceSortedIndex].contentEquals(word)) {
                        duplicateIndex = candidateDistanceSortedIndex
                    }
                    candidateDistanceSortedIndex++
                }
                if (candidateDistanceSortedIndex < maxSuggestionCount && candidateDistanceSortedIndex <= duplicateIndex) {
                    if (duplicateIndex < Int.MAX_VALUE) {
                        candidateWeights.removeAt(duplicateIndex)
                        candidates.removeAt(duplicateIndex)
                    }
                    candidateWeights.add(candidateDistanceSortedIndex, confidence)
                    candidates.add(candidateDistanceSortedIndex, word)
                    if (candidateWeights.size > maxSuggestionCount) {
                        candidateWeights.removeAt(maxSuggestionCount)
                        candidates.removeAt(maxSuggestionCount)
                    }
                }
            }
        }

        return candidates
    }

    override fun clear() {
        gesture.clear()
    }

    private fun calcLocationDistance(gesture1: Gesture, gesture2: Gesture): Float {
        var totalDistance = 0.0f
        for (i in 0 until SAMPLING_POINTS) {
            val x1 = gesture1.getX(i)
            val x2 = gesture2.getX(i)
            val y1 = gesture1.getY(i)
            val y2 = gesture2.getY(i)
            val distance = abs(x1 - x2) + abs(y1 - y2)
            totalDistance += distance
        }
        return totalDistance / SAMPLING_POINTS / 2
    }

    private fun calcGaussianProbability(value: Float, mean: Float, standardDeviation: Float): Float {
        val factor = 1.0 / (standardDeviation * sqrt(2 * PI))
        val exponent = ((value - mean) / standardDeviation).toDouble().pow(2.0)
        val probability = factor * exp(-1.0 / 2 * exponent)
        return probability.toFloat()
    }

    private fun calcShapeDistance(gesture1: Gesture, gesture2: Gesture): Float {
        var totalDistance = 0.0f
        for (i in 0 until SAMPLING_POINTS) {
            val x1 = gesture1.getX(i)
            val x2 = gesture2.getX(i)
            val y1 = gesture1.getY(i)
            val y2 = gesture2.getY(i)
            totalDistance += Gesture.distance(x1, y1, x2, y2)
        }
        return totalDistance
    }

    class Pruner(
        /**
         * The length difference between a user gesture and a word gesture above which a word will
         * be pruned.
         */
        private val lengthThreshold: Double,
        words: List<String>,
        keysByCharacter: SparseArrayCompat<GlideKey>,
    ) {

        /** A tree that provides fast access to words based on their first and last letter. */
        private val wordTree = Collections.synchronizedMap(HashMap<Pair<Int, Int>, ArrayList<String>>())
        private val cachedIdealGestures = ConcurrentHashMap<String, List<Gesture>>()

        fun getIdealGestures(
            word: String,
            keysByCharacter: SparseArrayCompat<GlideKey>,
        ): List<Gesture> {
            return cachedIdealGestures.getOrPut(word) {
                Gesture.generateIdealGestures(word, keysByCharacter)
            }
        }

        /**
         * Finds the words whose start and end letter are closest to the start and end points of the
         * user gesture.
         *
         * @param userGesture The current user gesture.
         * @param keys The keys on the keyboard.
         * @return A list of likely words.
         */
        fun pruneByExtremities(
            userGesture: Gesture,
            keys: Iterable<GlideKey>,
        ): ArrayList<String> {
            val remainingWords = ArrayList<String>()
            val startX = userGesture.getFirstX()
            val startY = userGesture.getFirstY()
            val endX = userGesture.getLastX()
            val endY = userGesture.getLastY()
            val startKeys = findNClosestKeys(startX, startY, EXTREMITY_NEIGHBOR_COUNT, keys)
            val endKeys = findNClosestKeys(endX, endY, EXTREMITY_NEIGHBOR_COUNT, keys)
            for (startKey in startKeys) {
                for (endKey in endKeys) {
                    val keyPair = Pair(startKey, endKey)
                    val wordsForKeys = synchronized(wordTree) { wordTree[keyPair] }
                    if (wordsForKeys != null) {
                        remainingWords.addAll(wordsForKeys)
                    }
                }
            }
            return remainingWords
        }

        /**
         * Finds the words whose ideal gesture length is within a certain threshold of the user
         * gesture's length.
         *
         * @param userGesture The current user gesture.
         * @param words A list of words to consider.
         * @return A list of words that remained after pruning the input list by length.
         */
        fun pruneByLength(
            userGesture: Gesture,
            words: ArrayList<String>,
            keysByCharacter: SparseArrayCompat<GlideKey>,
            keys: List<GlideKey>,
        ): ArrayList<String> {
            val remainingWords = ArrayList<String>()

            val key = keys.firstOrNull() ?: return arrayListOf()
            val radius = min(key.height, key.width)
            val userLength = userGesture.getLength()
            for (word in words) {
                val idealGestures = getIdealGestures(word, keysByCharacter)
                for (idealGesture in idealGestures) {
                    val wordIdealLength = idealGesture.getLength()
                    if (abs(userLength - wordIdealLength) < lengthThreshold * radius) {
                        remainingWords.add(word)
                        break
                    }
                }
            }
            return remainingWords
        }

        companion object {
            internal fun getFirstKeyLastKey(
                word: String,
                keysByCharacter: SparseArrayCompat<GlideKey>,
            ): Pair<Int, Int>? {
                if (word.isEmpty()) return null
                var firstKeyCode = -1
                for (i in word.indices) {
                    val codes = resolveKeyCodesForChar(word[i], keysByCharacter)
                    if (codes.isNotEmpty()) {
                        firstKeyCode = codes.first()
                        break
                    }
                }
                if (firstKeyCode < 0) return null

                var lastKeyCode = -1
                for (i in word.length - 1 downTo 0) {
                    val codes = resolveKeyCodesForChar(word[i], keysByCharacter)
                    if (codes.isNotEmpty()) {
                        lastKeyCode = codes.last()
                        break
                    }
                }
                if (lastKeyCode < 0) return null

                return firstKeyCode to lastKeyCode
            }

            /**
             * Finds a chosen number of keys closest to a given point on the keyboard.
             *
             * @param x X coordinate of the point.
             * @param y Y coordinate of the point.
             * @param n The number of keys to return.
             * @param keys The keys of the keyboard.
             * @return A list of the n closest key character codes.
             */
            private fun findNClosestKeys(
                x: Float,
                y: Float,
                n: Int,
                keys: Iterable<GlideKey>,
            ): Iterable<Int> {
                val keyDistances = HashMap<GlideKey, Float>()
                for (key in keys) {
                    val distance = Gesture.distance(
                        key.centerX,
                        key.centerY,
                        x,
                        y,
                    )
                    keyDistances[key] = distance
                }

                return keyDistances.entries
                    .sortedWith { c1, c2 -> c1.value.compareTo(c2.value) }
                    .take(n)
                    .map { it.key.code }
            }
        }

        init {
            synchronized(wordTree) {
                for (word in words) {
                    val keyPair = getFirstKeyLastKey(word, keysByCharacter)
                    keyPair?.let {
                        wordTree.getOrPut(keyPair) { arrayListOf() }.add(word)
                    }
                }
            }
        }
    }

    class Gesture(
        private val xs: FloatArray = FloatArray(MAX_SIZE),
        private val ys: FloatArray = FloatArray(MAX_SIZE),
        private var size: Int = 0,
    ) {
        private var cachedLength: Float = -1f

        companion object {
            private const val MAX_SIZE = 500

            fun generateIdealGestures(
                word: String,
                keysByCharacter: SparseArrayCompat<GlideKey>,
            ): List<Gesture> {
                val idealGesture = Gesture()
                val idealGestureWithLoops = Gesture()
                var previousKeyCode = -1
                var hasLoops = false

                // Add points for each resolved key in the word
                for (c in word) {
                    val keyCodes = resolveKeyCodesForChar(c, keysByCharacter)
                    for (code in keyCodes) {
                        val key = keysByCharacter[code] ?: continue

                        // We add a little loop on the key for duplicate consecutive letters
                        // so that we can differentiate words like pool and poll, lull and lul, etc.
                        if (previousKeyCode == code) {
                            // bottom right
                            idealGestureWithLoops.addPoint(
                                key.centerX + key.width / 4.0f,
                                key.centerY + key.height / 4.0f,
                            )
                            // top right
                            idealGestureWithLoops.addPoint(
                                key.centerX + key.width / 4.0f,
                                key.centerY - key.height / 4.0f,
                            )
                            // top left
                            idealGestureWithLoops.addPoint(
                                key.centerX - key.width / 4.0f,
                                key.centerY - key.height / 4.0f,
                            )
                            // bottom left
                            idealGestureWithLoops.addPoint(
                                key.centerX - key.width / 4.0f,
                                key.centerY + key.height / 4.0f,
                            )
                            hasLoops = true

                            idealGesture.addPoint(key.centerX, key.centerY)
                        } else {
                            idealGesture.addPoint(key.centerX, key.centerY)
                            idealGestureWithLoops.addPoint(key.centerX, key.centerY)
                        }
                        previousKeyCode = code
                    }
                }
                return when (hasLoops) {
                    true -> listOf(idealGesture, idealGestureWithLoops)
                    false -> listOf(idealGesture)
                }
            }

            fun distance(x1: Float, y1: Float, x2: Float, y2: Float): Float {
                return sqrt((x1 - x2).pow(2) + (y1 - y2).pow(2))
            }
        }

        val isEmpty: Boolean
            get() = size == 0

        fun addPoint(x: Float, y: Float) {
            if (size >= MAX_SIZE) {
                return
            }
            xs[size] = x
            ys[size] = y
            size += 1
            cachedLength = -1f
        }

        /**
         * Resamples the gesture into a new gesture with the chosen number of points by oversampling
         * it.
         *
         * @param numPoints The number of points that the new gesture will have.
         * @return An oversampled copy of the gesture.
         */
        fun resample(numPoints: Int): Gesture {
            val resampledGesture = Gesture()
            if (size == 0) {
                return resampledGesture
            }
            val totalLength = getLength()
            if (size == 1 || totalLength <= 1e-5f) {
                for (i in 0 until numPoints) {
                    resampledGesture.addPoint(xs[0], ys[0])
                }
                return resampledGesture
            }

            val interpointDistance = totalLength / numPoints
            resampledGesture.addPoint(xs[0], ys[0])
            var lastX = xs[0]
            var lastY = ys[0]
            var newX: Float
            var newY: Float
            var cumulativeError = 0.0f

            for (i in 0 until size - 1) {
                var dx = xs[i + 1] - xs[i]
                var dy = ys[i + 1] - ys[i]
                val norm = sqrt(dx.pow(2.0f) + dy.pow(2.0f))
                if (norm <= 1e-6f) continue
                dx /= norm
                dy /= norm

                // The number of evenly sampled points that fit between the two actual points
                var numNewPoints = norm / interpointDistance

                // Compensate for fractional point count accumulation
                cumulativeError += numNewPoints - numNewPoints.toInt()
                if (cumulativeError > 1) {
                    numNewPoints = (numNewPoints.toInt() + cumulativeError.toInt()).toFloat()
                    cumulativeError %= 1
                }
                for (j in 0 until numNewPoints.toInt()) {
                    newX = lastX + dx * interpointDistance
                    newY = lastY + dy * interpointDistance
                    lastX = newX
                    lastY = newY
                    resampledGesture.addPoint(newX, newY)
                }
            }
            while (resampledGesture.size < numPoints) {
                resampledGesture.addPoint(lastX, lastY)
            }
            return resampledGesture
        }

        fun normalizeByBoxSide(): Gesture {
            val normalizedGesture = Gesture()
            if (size == 0) return normalizedGesture

            var maxX = -1.0f
            var maxY = -1.0f
            var minX = 10000.0f
            var minY = 10000.0f

            for (i in 0 until size) {
                maxX = max(xs[i], maxX)
                maxY = max(ys[i], maxY)
                minX = min(xs[i], minX)
                minY = min(ys[i], minY)
            }

            val width = maxX - minX
            val height = maxY - minY
            val longestSide = max(max(width, height), 0.00001f)

            val centroidX = (width / 2 + minX) / longestSide
            val centroidY = (height / 2 + minY) / longestSide

            for (i in 0 until size) {
                val x = xs[i] / longestSide - centroidX
                val y = ys[i] / longestSide - centroidY
                normalizedGesture.addPoint(x, y)
            }

            return normalizedGesture
        }

        fun getFirstX(): Float = xs.getOrElse(0) { 0f }
        fun getFirstY(): Float = ys.getOrElse(0) { 0f }
        fun getLastX(): Float = if (size > 0) xs[size - 1] else 0f
        fun getLastY(): Float = if (size > 0) ys[size - 1] else 0f

        fun getLength(): Float {
            if (cachedLength >= 0f) return cachedLength
            var length = 0f
            for (i in 1 until size) {
                val previousX = xs[i - 1]
                val previousY = ys[i - 1]
                val currentX = xs[i]
                val currentY = ys[i]
                length += distance(previousX, previousY, currentX, currentY)
            }
            cachedLength = length
            return length
        }

        fun clear() {
            this.size = 0
            this.cachedLength = -1f
        }

        fun getX(i: Int): Float = if (i in 0 until size) xs[i] else 0f
        fun getY(i: Int): Float = if (i in 0 until size) ys[i] else 0f

        fun clone(): Gesture {
            return Gesture(xs.clone(), ys.clone(), size)
        }

        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (javaClass != other?.javaClass) return false

            other as Gesture

            if (this.size != other.size) return false

            for (i in 0 until size) {
                if (xs[i] != other.xs[i] || ys[i] != other.ys[i]) return false
            }

            return true
        }

        override fun hashCode(): Int {
            var result = size
            for (i in 0 until size) {
                result = 31 * result + xs[i].hashCode()
                result = 31 * result + ys[i].hashCode()
            }
            return result
        }
    }
}
