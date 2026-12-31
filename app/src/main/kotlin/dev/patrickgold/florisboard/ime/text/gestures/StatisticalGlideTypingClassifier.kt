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
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.nlp.AbArm
import dev.patrickgold.florisboard.ime.nlp.AbSwipeDecision
import dev.patrickgold.florisboard.ime.nlp.GlideSwipeTrace
import dev.patrickgold.florisboard.ime.nlp.InferenceDiagnostics
import dev.patrickgold.florisboard.ime.nlp.ScoredCandidateTrace
import dev.patrickgold.florisboard.ime.nlp.latin.PredictionEngineMode
import dev.patrickgold.florisboard.nlpManager
import java.text.Normalizer
import java.util.concurrent.ThreadLocalRandom
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Classifies glide typing gestures using a SHARK2-inspired probabilistic log-likelihood model:
 * - Exact arc-length polyline resampling (64 points, cached per word template)
 * - Shape, location, anisotropic start/end anchor, path-length, and ordered key-coverage terms
 * - Calibrated log-frequency prior over the [128..255] dictionary scale
 */
class StatisticalGlideTypingClassifier(
    private val wordProvider: (Subtype) -> List<String>,
    private val frequencyProvider: (Subtype, String) -> Double,
    private val contextBoostProvider: (Subtype, String?, String) -> Float = { _, _, _ -> 0f },
    private val trigramContextBoostProvider: ((Subtype, String?, String?, String) -> Float)? = null,
    private val weightsProvider: () -> ScoringWeights = { ScoringWeights.Default },
    private val traceListener: ((GlideSwipeTrace) -> Unit)? = null,
    private val llmTopCandidateScorer: ((String, Array<String>) -> FloatArray?)? = null,
    private val shadowComparisonCallback: ((String, List<ScoredCandidateTrace>, Float) -> Unit)? = null,
    private val abCoinFlip: () -> Boolean = { ThreadLocalRandom.current().nextBoolean() },
    private val abDecisionListener: ((AbSwipeDecision) -> Unit)? = null,
    private val activeModelLabelProvider: () -> String = { "llm" },
) : GlideTypingClassifier {

    data class ScoringWeights(
        val freqPriorWeight: Float = FREQ_PRIOR_WEIGHT,
        val contextBoostScale: Float = 1.0f,
        val turnCoverageWeight: Float = TURN_COVERAGE_WEIGHT,
        val acronymPenalty: Float = ACRONYM_GLIDE_PENALTY,
        val llmWeight: Float = 0f,
        val randomizedAbMode: Boolean = false,
    ) {
        companion object {
            val Default = ScoringWeights()
        }
    }

    constructor(context: Context) : this(
        nlpManager = context.nlpManager().value,
    )

    private constructor(nlpManager: dev.patrickgold.florisboard.ime.nlp.NlpManager) : this(
        wordProvider = { subtype -> nlpManager.getListOfWords(subtype) },
        frequencyProvider = { subtype, word -> nlpManager.getFrequencyForWord(subtype, word) },
        contextBoostProvider = { subtype, prevWord, word -> nlpManager.getContextBoostForWord(subtype, prevWord, word) },
        trigramContextBoostProvider = { subtype, prevPrevWord, prevWord, word ->
            nlpManager.getContextBoostForWord(subtype, prevWord, word, prevPrevWord)
        },
        weightsProvider = {
            val prefs by FlorisPreferenceStore
            val engineMode = prefs.llm.engineMode.get()
            ScoringWeights(
                freqPriorWeight = (prefs.glide.freqPriorWeightPercent.get().coerceIn(0, 800)) / 100f,
                contextBoostScale = (prefs.glide.contextBoostScalePercent.get().coerceIn(0, 200)) / 100f,
                turnCoverageWeight = (prefs.glide.turnCoverageWeightPercent.get().coerceIn(0, 200)) / 100f,
                acronymPenalty = (prefs.glide.acronymPenaltyPercent.get().coerceIn(0, 500)) / 100f,
                llmWeight = if (engineMode == PredictionEngineMode.LLM_HYBRID || engineMode == PredictionEngineMode.RANDOMIZED_AB) {
                    (prefs.llm.glideWeightPercent.get().coerceIn(0, 150)) / 100f
                } else {
                    0f
                },
                randomizedAbMode = engineMode == PredictionEngineMode.RANDOMIZED_AB,
            )
        },
        traceListener = { trace -> InferenceDiagnostics.recordGlideTrace(trace) },
        llmTopCandidateScorer = { contextText, candidates ->
            nlpManager.scoreLlmCandidatesIfWarm(contextText, candidates)
        },
        shadowComparisonCallback = { contextText, topTraces, _ ->
            val prefs by FlorisPreferenceStore
            if (prefs.llm.engineMode.get() == PredictionEngineMode.SHADOW_AB) {
                val weight = (prefs.llm.glideWeightPercent.get().coerceIn(0, 150)) / 100f
                nlpManager.runShadowLlmGlideComparison(contextText, topTraces, weight)
            }
        },
        abDecisionListener = { decision -> InferenceDiagnostics.recordAbSwipeProposed(decision) },
        activeModelLabelProvider = { nlpManager.activeLlmModelLabel },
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

    // Reusable per-swipe scratch buffers (only accessed on the serialized classifier path)
    private val dpBufA = FloatArray(SAMPLING_POINTS)
    private val dpBufB = FloatArray(SAMPLING_POINTS)
    private val turnX = FloatArray(MAX_TURNING_POINTS)
    private val turnY = FloatArray(MAX_TURNING_POINTS)
    private val turnW = FloatArray(MAX_TURNING_POINTS)
    private val turnStrengths = FloatArray(SAMPLING_POINTS)

    /**
     * The minimum squared distance between intermediate points to be added to a gesture.
     */
    private var distanceThresholdSquared = 0f

    companion object {
        /**
         * Base allowed length difference (in key radii) and proportional factor (of ideal length)
         * during coarse length pruning. Scaling with ideal path length prevents pruning long
         * back-and-forth zigzag words (e.g. "mañana", "español", "maison") when natural thumb
         * corner-cutting shortens the path by 15-25%.
         */
        private const val PRUNING_LENGTH_BASE = 5.0f
        private const val PRUNING_LENGTH_RATIO = 0.30f

        /**
         * Number of closest start/end keys to consider during extremity pruning.
         * 4 covers all four keys around any 2D grid corner intersection.
         */
        private const val EXTREMITY_NEIGHBOR_COUNT = 4

        /**
         * Number of evenly spaced arc-length samples for gesture comparison.
         */
        private const val SAMPLING_POINTS: Int = 64

        // Gaussian standard deviations for log-likelihood scoring (calibrated on 50k EN/ES/FR benchmarks)
        private const val SHAPE_SIGMA = 0.12f
        private const val LOCATION_SIGMA = 0.52f
        private const val EXTREMITY_SIGMA = 0.55f
        private const val LENGTH_SIGMA_BASE = 1.4f
        private const val LENGTH_SIGMA_RATIO = 0.16f
        private const val KEY_COVERAGE_SIGMA = 0.65f
        private const val KEY_COVERAGE_TOLERANCE = 0.35f
        private const val TURN_SIGMA = 0.75f
        private const val TURN_TOLERANCE = 0.50f
        private const val TURN_STRENGTH_THRESHOLD = 0.20f
        private const val MAX_TURNING_POINTS = 10

        // Weight on normalized log-frequency prior ((freq - 128) / 127 in [0, 1])
        private const val FREQ_PRIOR_WEIGHT = 4.2f

        // Glide-only penalty for unlearned all-caps acronyms (e.g. ABS, NFL, BBC, PDF, API)
        // so they don't hijack common words until the user actually uses them.
        private const val ACRONYM_GLIDE_PENALTY = 2.4f
        private const val ACRONYM_BOOST_RELIEF = 2.0f

        // Relative weights of geometric terms
        private const val SHAPE_WEIGHT = 1.0f
        private const val LOCATION_WEIGHT = 1.8f
        private const val EXTREMITY_WEIGHT = 1.4f
        private const val LENGTH_WEIGHT = 0.35f
        private const val KEY_COVERAGE_WEIGHT = 1.1f
        private const val TURN_COVERAGE_WEIGHT = 0.80f

        private const val SUGGESTION_CACHE_SIZE = 5
        private const val PRUNER_CACHE_SIZE = 5
        private const val TEMPLATE_CACHE_SIZE = 6000
        private const val LLM_RERANK_POOL_SIZE = 24

        private val EmptyIntArray = IntArray(0)

        /**
         * Returns true when [word] is an all-uppercase acronym/initialism with at least 2 letters
         * (e.g., `ABS`, `NFL`, `PDF`, `API`, `NASA`). Single-letter `I` and title-cased proper nouns
         * like `Mississippi` return false.
         */
        internal fun isAllCapsAcronym(word: String): Boolean {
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
        addGesturePoint(position.x, position.y, force = false)
    }

    fun addGesturePoint(position: GlideTypingGesture.Detector.Position, force: Boolean) {
        addGesturePoint(position.x, position.y, force = force)
    }

    fun addGesturePoint(x: Float, y: Float, force: Boolean) {
        if (!gesture.isEmpty && !force) {
            val dx = gesture.getLastX() - x
            val dy = gesture.getLastY() - y
            if (dx * dx + dy * dy > distanceThresholdSquared) {
                gesture.addPoint(x, y)
            }
        } else {
            // Avoid exact duplicate point on forced lift-off
            if (!gesture.isEmpty) {
                val dx = gesture.getLastX() - x
                val dy = gesture.getLastY() - y
                if (dx * dx + dy * dy <= 1e-4f) return
            }
            gesture.addPoint(x, y)
        }
    }

    override fun setLayout(keys: List<GlideKey>, subtype: Subtype) {
        if (keys.isEmpty()) return
        setWordData(subtype)
        if (layoutSubtype == subtype && this.keys == keys) {
            return
        }

        val layoutChanged = layoutSubtype == subtype

        keysByCharacter.clear()
        this.keys.clear()
        keys.forEach {
            keysByCharacter[it.code] = it
            this.keys.add(it)
        }
        layoutSubtype = subtype
        val threshold = keys.first().width / 5f
        distanceThresholdSquared = threshold * threshold
        lruSuggestionCache.evictAll()

        if ((wordDataSubtype == layoutSubtype) || layoutChanged) {
            initializePruner(layoutChanged)
        }
    }

    override fun setWordData(subtype: Subtype) {
        val fetchedWords = wordProvider(subtype)
        if (fetchedWords.isEmpty()) {
            return
        }
        if (wordDataSubtype == subtype && this.words === fetchedWords) {
            return
        }

        val wordsUpdated = this.words !== fetchedWords || this.words.size != fetchedWords.size
        this.words = fetchedWords
        this.wordDataSubtype = subtype
        if (wordsUpdated) {
            lruSuggestionCache.evictAll()
        }
        if (wordDataSubtype == layoutSubtype && this.keys.isNotEmpty()) {
            initializePruner(wordsUpdated)
        }
    }

    private fun initializePruner(invalidateCache: Boolean) {
        val currentSubtype = this.layoutSubtype ?: return
        val cached = when {
            invalidateCache -> null
            else -> prunerCache.get(currentSubtype)
        }
        if (cached == null) {
            this.pruner = Pruner(
                PRUNING_LENGTH_BASE,
                PRUNING_LENGTH_RATIO,
                this.words,
                keysByCharacter,
                frequencyProvider = { w -> frequencyProvider(currentSubtype, w) },
            )
            prunerCache.put(currentSubtype, this.pruner)
        } else {
            this.pruner = cached
        }
        this.currentSubtype = currentSubtype
    }

    override fun initGestureFromPointerData(pointerData: GlideTypingGesture.Detector.PointerData) {
        val positions = pointerData.positions
        for (i in positions.indices) {
            addGesturePoint(positions[i], force = i == positions.lastIndex)
        }
    }

    private data class SuggestionCacheKey(
        val gesture: Gesture,
        val maxSuggestionCount: Int,
        val previousWord: String?,
        val prevPrevWord: String? = null,
        val weights: ScoringWeights = ScoringWeights.Default,
        val llmContextTail: String? = null,
        val gestureCompleted: Boolean = false,
    )

    private val lruSuggestionCache = LruCache<SuggestionCacheKey, List<String>>(SUGGESTION_CACHE_SIZE)

    fun invalidateSuggestionCache() {
        lruSuggestionCache.evictAll()
    }

    override fun getSuggestions(maxSuggestionCount: Int, gestureCompleted: Boolean): List<String> {
        return getSuggestions(maxSuggestionCount, gestureCompleted, previousWord = null, prevPrevWord = null, contextText = null)
    }

    fun getSuggestions(
        maxSuggestionCount: Int,
        gestureCompleted: Boolean,
        previousWord: String?,
        prevPrevWord: String? = null,
        contextText: String? = null,
    ): List<String> {
        if (!ready || gesture.isEmpty) return emptyList()
        val normalizedPrev = previousWord?.trim()?.lowercase()?.takeIf { it.isNotEmpty() }
        val normalizedPrevPrev = prevPrevWord?.trim()?.lowercase()?.takeIf { it.isNotEmpty() }
        val weights = weightsProvider()
        val llmContextTail = if (weights.llmWeight > 0f && !contextText.isNullOrBlank()) {
            contextText.trimEnd().takeLast(64)
        } else {
            null
        }
        // In Blind Randomized A/B mode on commit, always draw a fresh independent coin flip
        if (weights.randomizedAbMode && gestureCompleted) {
            return unCachedGetSuggestions(
                maxSuggestionCount = maxSuggestionCount,
                previousWord = normalizedPrev,
                prevPrevWord = normalizedPrevPrev,
                contextText = contextText,
                weights = weights,
                gestureCompleted = true,
            )
        }
        val lookupKey = SuggestionCacheKey(
            this.gesture,
            maxSuggestionCount,
            normalizedPrev,
            normalizedPrevPrev,
            weights,
            llmContextTail,
            gestureCompleted,
        )
        return when (val cached = lruSuggestionCache.get(lookupKey)) {
            null -> {
                val suggestions = unCachedGetSuggestions(
                    maxSuggestionCount = maxSuggestionCount,
                    previousWord = normalizedPrev,
                    prevPrevWord = normalizedPrevPrev,
                    contextText = contextText,
                    weights = weights,
                    gestureCompleted = gestureCompleted,
                )
                lruSuggestionCache.put(
                    SuggestionCacheKey(
                        this.gesture.clone(),
                        maxSuggestionCount,
                        normalizedPrev,
                        normalizedPrevPrev,
                        weights,
                        llmContextTail,
                        gestureCompleted,
                    ),
                    suggestions,
                )
                suggestions
            }
            else -> cached
        }
    }

    private fun unCachedGetSuggestions(
        maxSuggestionCount: Int,
        previousWord: String?,
        prevPrevWord: String?,
        contextText: String?,
        weights: ScoringWeights,
        gestureCompleted: Boolean,
    ): List<String> {
        val startNs = if (traceListener != null || (weights.randomizedAbMode && gestureCompleted)) System.nanoTime() else 0L
        val useRandomizedAb = weights.randomizedAbMode && gestureCompleted && weights.llmWeight > 0f &&
            llmTopCandidateScorer != null && !contextText.isNullOrBlank()
        val useLlmRerank = !weights.randomizedAbMode && weights.llmWeight > 0f &&
            llmTopCandidateScorer != null && !contextText.isNullOrBlank()
        val runShadow = !weights.randomizedAbMode && gestureCompleted && shadowComparisonCallback != null &&
            !contextText.isNullOrBlank()
        val poolLimit = if (useLlmRerank || useRandomizedAb || runShadow) {
            maxOf(maxSuggestionCount, LLM_RERANK_POOL_SIZE)
        } else {
            maxSuggestionCount
        }
        val collectTraces = traceListener != null || runShadow

        val candidates = ArrayList<String>(poolLimit + 1)
        val candidateScores = ArrayList<Float>(poolLimit + 1) // higher log-score is better
        val candidateTraces = if (collectTraces) ArrayList<ScoredCandidateTrace>(poolLimit + 1) else null
        val sampleKey = keys.firstOrNull() ?: return emptyList()
        val subtype = currentSubtype ?: return emptyList()
        val keyW = sampleKey.width.coerceAtLeast(1f)
        val keyH = sampleKey.height.coerceAtLeast(1f)
        val radius = min(keyW, keyH)

        val userGesture = gesture.resample(SAMPLING_POINTS)
        val normalizedUserGesture = userGesture.normalizeByBoxSide()
        val userLength = gesture.getLength()
        val userStartX = gesture.getFirstX()
        val userStartY = gesture.getFirstY()
        val userEndX = gesture.getLastX()
        val userEndY = gesture.getLastY()

        val remainingWords = pruner.pruneByExtremitiesAndLength(gesture, userLength, this.keys, radius)
        val turnCount = extractTurningPoints(
            resampledUser = userGesture,
            userLength = userLength,
            radius = radius,
            outX = turnX,
            outY = turnY,
            outW = turnW,
        )

        val freqWeight = weights.freqPriorWeight
        val ctxScale = weights.contextBoostScale
        val turnWeight = weights.turnCoverageWeight
        val baseAcronymPenalty = weights.acronymPenalty
        val extSigmaSq = EXTREMITY_SIGMA * EXTREMITY_SIGMA
        val covSigmaSq = KEY_COVERAGE_SIGMA * KEY_COVERAGE_SIGMA
        val turnSigmaSq = TURN_SIGMA * TURN_SIGMA
        val invKeyW = 1f / keyW
        val invKeyH = 1f / keyH
        val invRadius = 1f / radius

        for (i in remainingWords.indices) {
            val word = remainingWords[i]
            val cutoff = if (candidateScores.size >= poolLimit) {
                candidateScores[poolLimit - 1]
            } else {
                Float.NEGATIVE_INFINITY
            }

            val rawFreqNorm = frequencyProvider(subtype, word).toFloat()
            val freqPrior = (((rawFreqNorm * 255f) - 128f) / 127f).coerceIn(0f, 1f)
            val rawContextBoost = trigramContextBoostProvider?.invoke(subtype, prevPrevWord, previousWord, word)
                ?: contextBoostProvider(subtype, previousWord, word)
            val scaledContextBoost = rawContextBoost * ctxScale
            val acronymPenalty = if (baseAcronymPenalty > 0f && isAllCapsAcronym(word)) {
                (baseAcronymPenalty - rawContextBoost.coerceAtLeast(0f) * ACRONYM_BOOST_RELIEF).coerceAtLeast(0f)
            } else {
                0f
            }
            val freqTerm = freqWeight * freqPrior
            val priorSum = freqTerm + scaledContextBoost - acronymPenalty

            val templates = pruner.getIdealTemplates(word, keysByCharacter)
            if (templates.isEmpty()) continue

            var bestWordScore = Float.NEGATIVE_INFINITY
            var bestShape = 0f
            var bestLoc = 0f
            var bestExt = 0f
            var bestLen = 0f
            var bestCov = 0f
            var bestTurn = 0f
            for (t in templates.indices) {
                val template = templates[t]
                val effectiveCutoff = max(cutoff, bestWordScore)

                // Exact branch-and-bound: every geometric term is <= 0, so we evaluate the
                // cheapest terms first (extremity + length -> location -> shape -> DP coverage -> DP turns)
                // and abort immediately the instant the upper bound drops below effectiveCutoff.

                // 1. Start & end key anchor log-likelihood (O(1))
                val startDx = (userStartX - template.startKey.centerX) * invKeyW
                val startDy = (userStartY - template.startKey.centerY) * invKeyH
                val endDx = (userEndX - template.endKey.centerX) * invKeyW
                val endDy = (userEndY - template.endKey.centerY) * invKeyH
                val startDistSq = startDx * startDx + startDy * startDy
                val endDistSq = endDx * endDx + endDy * endDy
                val extTerm = EXTREMITY_WEIGHT * (-0.5f * (startDistSq + endDistSq) / extSigmaSq)

                // 2. Scale-aware path-length difference log-likelihood (O(1))
                val templateLenInRadii = template.length * invRadius
                val lenDiff = abs(userLength - template.length) * invRadius
                val lenSigma = LENGTH_SIGMA_BASE + LENGTH_SIGMA_RATIO * templateLenInRadii
                val lenNorm = lenDiff / lenSigma
                val lenTerm = LENGTH_WEIGHT * (-0.5f * lenNorm * lenNorm)

                val upper0 = priorSum + extTerm + lenTerm
                if (upper0 <= effectiveCutoff) continue

                // 3. Location log-likelihood with exact stride-8-first early abort
                val maxLocSum = if (effectiveCutoff == Float.NEGATIVE_INFINITY) {
                    Float.POSITIVE_INFINITY
                } else {
                    val budget = upper0 - effectiveCutoff
                    SAMPLING_POINTS * LOCATION_SIGMA * sqrt(2f * budget / LOCATION_WEIGHT)
                }
                val avgLocDist = calcAnisotropicLocationDistanceBounded(
                    template.resampled, userGesture, invKeyW, invKeyH, maxLocSum
                )
                if (avgLocDist.isNaN()) continue
                val locNorm = avgLocDist / LOCATION_SIGMA
                val locTerm = LOCATION_WEIGHT * (-0.5f * locNorm * locNorm)

                val upper1 = upper0 + locTerm
                if (upper1 <= effectiveCutoff) continue

                // 4. Shape log-likelihood with exact stride-8-first early abort
                val maxShapeSum = if (effectiveCutoff == Float.NEGATIVE_INFINITY) {
                    Float.POSITIVE_INFINITY
                } else {
                    val budget = upper1 - effectiveCutoff
                    SAMPLING_POINTS * SHAPE_SIGMA * sqrt(2f * budget / SHAPE_WEIGHT)
                }
                val avgShapeDist = calcMeanEuclideanDistanceBounded(
                    template.normalized, normalizedUserGesture, maxShapeSum
                )
                if (avgShapeDist.isNaN()) continue
                val shapeNorm = avgShapeDist / SHAPE_SIGMA
                val shapeTerm = SHAPE_WEIGHT * (-0.5f * shapeNorm * shapeNorm)

                val upper2 = upper1 + shapeTerm
                if (upper2 <= effectiveCutoff) continue

                // 5. Globally optimal monotonic key-sequence coverage log-likelihood (DP alignment - recall)
                val excessKeyMissSq = calcOrderedKeyCoverageErrorSq(
                    template.keySequence, userGesture, keyW, keyH, dpBufA, dpBufB
                )
                val covTerm = KEY_COVERAGE_WEIGHT * (-0.5f * excessKeyMissSq / covSigmaSq)

                val upper3 = upper2 + covTerm
                if (upper3 <= effectiveCutoff) continue

                // 6. Turning-point precision log-likelihood: candidate polyline must explain sharp bends made by user
                val turnMissSq = if (turnCount > 0 && turnWeight > 0f) {
                    calcTurningPointCoverageErrorSq(
                        turnX, turnY, turnW, turnCount, template.resampled, keyW, keyH, dpBufA, dpBufB
                    )
                } else {
                    0f
                }
                val turnTerm = turnWeight * (-0.5f * turnMissSq / turnSigmaSq)

                val totalScore = upper3 + turnTerm

                if (totalScore > bestWordScore) {
                    bestWordScore = totalScore
                    if (candidateTraces != null) {
                        bestShape = shapeTerm
                        bestLoc = locTerm
                        bestExt = extTerm
                        bestLen = lenTerm
                        bestCov = covTerm
                        bestTurn = turnTerm
                    }
                }
            }

            if (bestWordScore == Float.NEGATIVE_INFINITY) continue

            // Insert into descending-score top-K list
            var insertIdx = 0
            while (insertIdx < candidateScores.size && candidateScores[insertIdx] >= bestWordScore) {
                insertIdx++
            }
            if (insertIdx < poolLimit) {
                candidateScores.add(insertIdx, bestWordScore)
                candidates.add(insertIdx, word)
                candidateTraces?.add(
                    insertIdx,
                    ScoredCandidateTrace(
                        word = word,
                        totalScore = bestWordScore,
                        shapeTerm = bestShape,
                        locTerm = bestLoc,
                        extremityTerm = bestExt,
                        lengthTerm = bestLen,
                        coverageTerm = bestCov,
                        turnTerm = bestTurn,
                        freqTerm = freqTerm,
                        lmBoostTerm = scaledContextBoost,
                        acronymPenalty = acronymPenalty,
                    ),
                )
                if (candidateScores.size > poolLimit) {
                    candidateScores.removeAt(poolLimit)
                    candidates.removeAt(poolLimit)
                    candidateTraces?.removeAt(poolLimit)
                }
            }
        }

        // Optional Shadow A/B comparison (fire-and-forget on background thread, zero swipe latency)
        if (runShadow && candidateTraces != null && candidateTraces.size >= 2 && contextText != null) {
            shadowComparisonCallback?.invoke(contextText, candidateTraces.toList(), weights.llmWeight)
        }

        // Optional Blind Randomized A/B (50/50 per-swipe flip between N-gram Arm A and LLM Arm B)
        val scorer = llmTopCandidateScorer
        if (useRandomizedAb && scorer != null && contextText != null && candidates.isNotEmpty()) {
            val ngramTop1 = candidates[0]
            val boosts = scorer.invoke(contextText, candidates.toTypedArray())
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000f
            if (boosts == null || boosts.size != candidates.size) {
                abDecisionListener?.invoke(
                    AbSwipeDecision(
                        timestampMs = System.currentTimeMillis(),
                        modelLabel = activeModelLabelProvider(),
                        arm = AbArm.COLD_FALLBACK,
                        ngramTop1 = ngramTop1,
                        llmTop1 = null,
                        disagreed = false,
                        glideMs = elapsedMs,
                    )
                )
            } else {
                val n = candidates.size
                val llmScores = FloatArray(n) { i -> candidateScores[i] + weights.llmWeight * boosts[i] }
                val order = IntArray(n) { it }
                for (i in 1 until n) {
                    val keyIdx = order[i]
                    val keyScore = llmScores[keyIdx]
                    var j = i - 1
                    while (j >= 0 && llmScores[order[j]] < keyScore) {
                        order[j + 1] = order[j]
                        j--
                    }
                    order[j + 1] = keyIdx
                }
                val llmTop1 = candidates[order[0]]
                val disagreed = !ngramTop1.equals(llmTop1, ignoreCase = true)
                val pickLlm = abCoinFlip.invoke()
                if (pickLlm) {
                    val sortedCandidates = ArrayList<String>(n)
                    val sortedTraces = candidateTraces?.let { ArrayList<ScoredCandidateTrace>(n) }
                    for (idx in order) {
                        val llmTerm = weights.llmWeight * boosts[idx]
                        sortedCandidates.add(candidates[idx])
                        if (candidateTraces != null && sortedTraces != null) {
                            val t = candidateTraces[idx]
                            sortedTraces.add(t.copy(totalScore = t.totalScore + llmTerm, llmBoostTerm = llmTerm))
                        }
                    }
                    candidates.clear()
                    candidates.addAll(sortedCandidates)
                    if (candidateTraces != null && sortedTraces != null) {
                        candidateTraces.clear()
                        candidateTraces.addAll(sortedTraces)
                    }
                }
                abDecisionListener?.invoke(
                    AbSwipeDecision(
                        timestampMs = System.currentTimeMillis(),
                        modelLabel = activeModelLabelProvider(),
                        arm = if (pickLlm) AbArm.LLM else AbArm.NGRAM,
                        ngramTop1 = ngramTop1,
                        llmTop1 = llmTop1,
                        disagreed = disagreed,
                        glideMs = (System.nanoTime() - startNs) / 1_000_000f,
                    )
                )
            }
        } else if (useLlmRerank && scorer != null && contextText != null && candidates.isNotEmpty()) {
            // Optional LLM Hybrid top-K re-ranking (single O(1) JNI lookup against pre-evaluated logits)
            val boosts = scorer.invoke(contextText, candidates.toTypedArray())
            if (boosts != null && boosts.size == candidates.size) {
                val n = candidates.size
                val order = IntArray(n) { it }
                for (i in 0 until n) {
                    val llmTerm = weights.llmWeight * boosts[i]
                    candidateScores[i] = candidateScores[i] + llmTerm
                    candidateTraces?.let { traces ->
                        val t = traces[i]
                        traces[i] = t.copy(
                            totalScore = t.totalScore + llmTerm,
                            llmBoostTerm = llmTerm,
                        )
                    }
                }
                // Simple insertion sort on small pool (<= 24 items)
                for (i in 1 until n) {
                    val keyIdx = order[i]
                    val keyScore = candidateScores[keyIdx]
                    var j = i - 1
                    while (j >= 0 && candidateScores[order[j]] < keyScore) {
                        order[j + 1] = order[j]
                        j--
                    }
                    order[j + 1] = keyIdx
                }
                val sortedCandidates = ArrayList<String>(n)
                val sortedTraces = candidateTraces?.let { ArrayList<ScoredCandidateTrace>(n) }
                for (idx in order) {
                    sortedCandidates.add(candidates[idx])
                    if (candidateTraces != null && sortedTraces != null) {
                        sortedTraces.add(candidateTraces[idx])
                    }
                }
                candidates.clear()
                candidates.addAll(sortedCandidates)
                if (candidateTraces != null && sortedTraces != null) {
                    candidateTraces.clear()
                    candidateTraces.addAll(sortedTraces)
                }
            }
        }

        val finalCandidates = if (candidates.size > maxSuggestionCount) {
            ArrayList(candidates.subList(0, maxSuggestionCount))
        } else {
            candidates
        }

        if (traceListener != null && candidateTraces != null) {
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000f
            traceListener.invoke(
                GlideSwipeTrace(
                    timestampMs = System.currentTimeMillis(),
                    prevPrevWord = prevPrevWord,
                    prevWord = previousWord,
                    rawPointCount = gesture.pointCount,
                    pathLengthInRadii = userLength / radius,
                    turningPointCount = turnCount,
                    prunedCandidateCount = remainingWords.size,
                    inferenceTimeMs = elapsedMs,
                    topCandidates = candidateTraces.take(5),
                    isCommit = gestureCompleted,
                )
            )
        }

        return finalCandidates
    }

    override fun clear() {
        gesture.clear()
    }

    /**
     * Exact 64-point mean Euclidean distance with stride-8-first sampling and early abort:
     * sums the 8 coarse landmarks first so mismatched shapes exceed [maxSum] immediately,
     * then finishes the remaining 56 points for exact parity on survivors.
     */
    private fun calcMeanEuclideanDistanceBounded(g1: Gesture, g2: Gesture, maxSum: Float): Float {
        var total = 0f
        // Coarse pass: 8 evenly spaced landmarks
        var i = 0
        while (i < SAMPLING_POINTS) {
            val dx = g1.getX(i) - g2.getX(i)
            val dy = g1.getY(i) - g2.getY(i)
            total += sqrt(dx * dx + dy * dy)
            i += 8
        }
        if (total > maxSum) return Float.NaN

        // Fine pass: remaining 56 points with periodic bound checks
        for (block in 0 until SAMPLING_POINTS step 8) {
            for (k in 1 until 8) {
                val idx = block + k
                val dx = g1.getX(idx) - g2.getX(idx)
                val dy = g1.getY(idx) - g2.getY(idx)
                total += sqrt(dx * dx + dy * dy)
            }
            if (total > maxSum) return Float.NaN
        }
        return total / SAMPLING_POINTS
    }

    /**
     * Exact 64-point anisotropic location distance with stride-8-first sampling and early abort.
     */
    private fun calcAnisotropicLocationDistanceBounded(
        g1: Gesture,
        g2: Gesture,
        invW: Float,
        invH: Float,
        maxSum: Float,
    ): Float {
        var total = 0f
        var i = 0
        while (i < SAMPLING_POINTS) {
            val dx = (g1.getX(i) - g2.getX(i)) * invW
            val dy = (g1.getY(i) - g2.getY(i)) * invH
            total += sqrt(dx * dx + dy * dy)
            i += 8
        }
        if (total > maxSum) return Float.NaN

        for (block in 0 until SAMPLING_POINTS step 8) {
            for (k in 1 until 8) {
                val idx = block + k
                val dx = (g1.getX(idx) - g2.getX(idx)) * invW
                val dy = (g1.getY(idx) - g2.getY(idx)) * invH
                total += sqrt(dx * dx + dy * dy)
            }
            if (total > maxSum) return Float.NaN
        }
        return total / SAMPLING_POINTS
    }

    /**
     * Computes the globally optimal monotonic alignment cost (sum of squared excess distances
     * beyond [KEY_COVERAGE_TOLERANCE]) for intermediate keys of [keySequence] along [resampledUser]
     * using O(M * N) running-minimum dynamic programming. Handles words with repeated letters
     * (e.g. "Kellen", "galaxy", "remember", "there") without greedy jumps.
     */
    private fun calcOrderedKeyCoverageErrorSq(
        keySequence: Array<GlideKey>,
        resampledUser: Gesture,
        keyW: Float,
        keyH: Float,
        bufA: FloatArray,
        bufB: FloatArray,
    ): Float {
        val keyCount = keySequence.size
        if (keyCount <= 2) return 0f
        val invW = 1f / keyW
        val invH = 1f / keyH
        var prev = bufA
        var curr = bufB
        prev.fill(0f)

        for (kIdx in 1 until keyCount - 1) {
            val key = keySequence[kIdx]
            val kx = key.centerX
            val ky = key.centerY
            var runningMin = Float.POSITIVE_INFINITY
            for (p in 0 until SAMPLING_POINTS) {
                if (prev[p] < runningMin) runningMin = prev[p]
                val dx = (resampledUser.getX(p) - kx) * invW
                val dy = (resampledUser.getY(p) - ky) * invH
                val excess = sqrt(dx * dx + dy * dy) - KEY_COVERAGE_TOLERANCE
                val cost = if (excess > 0f) excess * excess else 0f
                curr[p] = runningMin + cost
            }
            val tmp = prev
            prev = curr
            curr = tmp
        }

        var best = Float.POSITIVE_INFINITY
        for (p in 0 until SAMPLING_POINTS) {
            if (prev[p] < best) best = prev[p]
        }
        return best
    }

    /**
     * Detects sharp intentional turning points (corners/reversals) along the resampled user gesture
     * using a key-scale adaptive chord stride and local non-maximum suppression.
     *
     * Returns the number of turning points written into [outX], [outY], [outW].
     */
    private fun extractTurningPoints(
        resampledUser: Gesture,
        userLength: Float,
        radius: Float,
        outX: FloatArray,
        outY: FloatArray,
        outW: FloatArray,
    ): Int {
        if (userLength < radius * 1.5f) return 0
        val stepLen = userLength / (SAMPLING_POINTS - 1)
        val stride = (0.75f * radius / stepLen.coerceAtLeast(1e-3f)).toInt().coerceIn(2, 6)
        val minChordSq = (0.20f * radius) * (0.20f * radius)
        val endMarginSq = (0.75f * radius) * (0.75f * radius)
        val startX = resampledUser.getX(0)
        val startY = resampledUser.getY(0)
        val endX = resampledUser.getX(SAMPLING_POINTS - 1)
        val endY = resampledUser.getY(SAMPLING_POINTS - 1)

        val strengths = turnStrengths
        strengths.fill(0f)
        for (i in stride until SAMPLING_POINTS - stride) {
            val cx = resampledUser.getX(i)
            val cy = resampledUser.getY(i)
            // Skip points right on top of start/end anchors (already scored by extremityLogP)
            val dStartSq = (cx - startX) * (cx - startX) + (cy - startY) * (cy - startY)
            if (dStartSq < endMarginSq) continue
            val dEndSq = (cx - endX) * (cx - endX) + (cy - endY) * (cy - endY)
            if (dEndSq < endMarginSq) continue

            val v1x = cx - resampledUser.getX(i - stride)
            val v1y = cy - resampledUser.getY(i - stride)
            val v2x = resampledUser.getX(i + stride) - cx
            val v2y = resampledUser.getY(i + stride) - cy
            val len1Sq = v1x * v1x + v1y * v1y
            val len2Sq = v2x * v2x + v2y * v2y
            if (len1Sq < minChordSq || len2Sq < minChordSq) continue

            val cosTheta = ((v1x * v2x + v1y * v2y) / sqrt(len1Sq * len2Sq)).coerceIn(-1f, 1f)
            val turnStrength = (1f - cosTheta) * 0.5f // 0 = straight, 0.5 = 90 deg, 1.0 = 180 deg
            if (turnStrength >= TURN_STRENGTH_THRESHOLD) {
                strengths[i] = turnStrength
            }
        }

        // Non-maximum suppression within +/- stride window
        var count = 0
        for (i in stride until SAMPLING_POINTS - stride) {
            val s = strengths[i]
            if (s <= 0f) continue
            var isPeak = true
            val lo = max(stride, i - stride)
            val hi = min(SAMPLING_POINTS - 1 - stride, i + stride)
            for (j in lo..hi) {
                if (j == i) continue
                if (strengths[j] > s || (strengths[j] == s && j < i)) {
                    isPeak = false
                    break
                }
            }
            if (!isPeak) continue

            val weight = ((s - TURN_STRENGTH_THRESHOLD) / (1f - TURN_STRENGTH_THRESHOLD))
                .coerceIn(0.25f, 1.0f)
            if (count < MAX_TURNING_POINTS) {
                outX[count] = resampledUser.getX(i)
                outY[count] = resampledUser.getY(i)
                outW[count] = weight
                count++
            }
        }
        return count
    }

    /**
     * Globally optimal monotonic DP alignment checking that every sharp turning point the user
     * deliberately made is explained by the candidate's ideal polyline [templateResampled]
     * (precision counterpart to [calcOrderedKeyCoverageErrorSq]).
     *
     * Measuring against the polyline rather than only discrete key centers prevents false penalties
     * when a human naturally cuts a 180-degree corner (the cut apex still lies on the true word's
     * incoming/outgoing segments), while still penalizing subsequence impostors that skip the detour.
     */
    private fun calcTurningPointCoverageErrorSq(
        turnX: FloatArray,
        turnY: FloatArray,
        turnW: FloatArray,
        turnCount: Int,
        templateResampled: Gesture,
        keyW: Float,
        keyH: Float,
        bufA: FloatArray,
        bufB: FloatArray,
    ): Float {
        if (turnCount == 0) return 0f
        val invW = 1f / keyW
        val invH = 1f / keyH
        // Sample every 2nd point of the 64-point resampled template (32 points -> fast and dense)
        val sampleCount = SAMPLING_POINTS / 2
        var prev = bufA
        var curr = bufB
        for (s in 0 until sampleCount) prev[s] = 0f

        for (t in 0 until turnCount) {
            val tx = turnX[t]
            val ty = turnY[t]
            val tw = turnW[t]
            var runningMin = Float.POSITIVE_INFINITY
            for (s in 0 until sampleCount) {
                if (prev[s] < runningMin) runningMin = prev[s]
                val pIdx = s * 2
                val dx = (tx - templateResampled.getX(pIdx)) * invW
                val dy = (ty - templateResampled.getY(pIdx)) * invH
                val excess = sqrt(dx * dx + dy * dy) - TURN_TOLERANCE
                val cost = if (excess > 0f) tw * excess * excess else 0f
                curr[s] = runningMin + cost
            }
            val tmp = prev
            prev = curr
            curr = tmp
        }

        var best = Float.POSITIVE_INFINITY
        for (s in 0 until sampleCount) {
            if (prev[s] < best) best = prev[s]
        }
        return best
    }

    data class CachedIdealTemplate(
        val resampled: Gesture,
        val normalized: Gesture,
        val length: Float,
        val startKey: GlideKey,
        val endKey: GlideKey,
        val keySequence: Array<GlideKey>,
    )

    class Pruner(
        private val lengthBaseThreshold: Float,
        private val lengthRatioThreshold: Float,
        words: List<String>,
        keysByCharacter: SparseArrayCompat<GlideKey>,
        frequencyProvider: (String) -> Double = { 0.0 },
    ) {
        private class WordBucket(
            val words: Array<String>,
            val straightLens: FloatArray,
            val loopLens: FloatArray,
        )

        /** Immutable read-only lookup from packed (firstKeyCode, lastKeyCode) -> WordBucket. */
        private val wordTree: HashMap<Long, WordBucket>
        /** Bounded LRU cache of 64-point resampled/normalized templates (only built for length-passing words). */
        private val cachedTemplates = LruCache<String, List<CachedIdealTemplate>>(TEMPLATE_CACHE_SIZE)

        fun getIdealTemplates(
            word: String,
            keysByCharacter: SparseArrayCompat<GlideKey>,
        ): List<CachedIdealTemplate> {
            cachedTemplates.get(word)?.let { return it }
            val built = buildIdealTemplates(word, keysByCharacter)
            cachedTemplates.put(word, built)
            return built
        }

        private fun buildIdealTemplates(
            word: String,
            keysByCharacter: SparseArrayCompat<GlideKey>,
        ): List<CachedIdealTemplate> {
            val keySeq = ArrayList<GlideKey>(word.length)
            var prevCode = -1
            for (c in word) {
                val codes = resolveKeyCodesForChar(c, keysByCharacter)
                for (code in codes) {
                    val key = keysByCharacter[code] ?: continue
                    if (code != prevCode) {
                        keySeq.add(key)
                        prevCode = code
                    }
                }
            }
            if (keySeq.isEmpty()) return emptyList()
            val seqArray = keySeq.toTypedArray()
            val startKey = seqArray.first()
            val endKey = seqArray.last()

            val rawGestures = Gesture.generateIdealGestures(word, keysByCharacter)
            return rawGestures.map { raw ->
                val resampled = raw.resample(SAMPLING_POINTS)
                val normalized = resampled.normalizeByBoxSide()
                CachedIdealTemplate(
                    resampled = resampled,
                    normalized = normalized,
                    length = raw.getLength(),
                    startKey = startKey,
                    endKey = endKey,
                    keySequence = seqArray,
                )
            }
        }

        /**
         * Single-pass extremity + length pruning using precomputed ideal polyline lengths.
         * Zero synchronization, zero Pair boxing, and zero template builds for length-rejected words.
         */
        fun pruneByExtremitiesAndLength(
            userGesture: Gesture,
            userLength: Float,
            keys: List<GlideKey>,
            radius: Float,
        ): ArrayList<String> {
            val remainingWords = ArrayList<String>(128)
            val startKeys = findNClosestKeys(
                userGesture.getFirstX(),
                userGesture.getFirstY(),
                EXTREMITY_NEIGHBOR_COUNT,
                keys,
            )
            val endKeys = findNClosestKeys(
                userGesture.getLastX(),
                userGesture.getLastY(),
                EXTREMITY_NEIGHBOR_COUNT,
                keys,
            )
            val baseDiff = lengthBaseThreshold * radius
            for (si in startKeys.indices) {
                val startKey = startKeys[si]
                for (ei in endKeys.indices) {
                    val bucket = wordTree[packKeyPair(startKey, endKeys[ei])] ?: continue
                    val bucketWords = bucket.words
                    val straightLens = bucket.straightLens
                    val loopLens = bucket.loopLens
                    for (j in bucketWords.indices) {
                        val sLen = straightLens[j]
                        if (abs(userLength - sLen) < baseDiff + lengthRatioThreshold * sLen) {
                            remainingWords.add(bucketWords[j])
                        } else {
                            val lLen = loopLens[j]
                            if (lLen != sLen && abs(userLength - lLen) < baseDiff + lengthRatioThreshold * lLen) {
                                remainingWords.add(bucketWords[j])
                            }
                        }
                    }
                }
            }
            return remainingWords
        }

        companion object {
            private fun packKeyPair(firstCode: Int, lastCode: Int): Long {
                return (firstCode.toLong() shl 32) or (lastCode.toLong() and 0xFFFF_FFFFL)
            }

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
             * Finds the [n] closest key codes to `(x, y)` using anisotropic squared distance
             * (normalized by key width & height) with zero HashMap allocations.
             */
            private fun findNClosestKeys(
                x: Float,
                y: Float,
                n: Int,
                keys: List<GlideKey>,
            ): IntArray {
                val k = min(n, keys.size)
                val bestCodes = IntArray(k) { -1 }
                val bestDists = FloatArray(k) { Float.POSITIVE_INFINITY }

                for (i in keys.indices) {
                    val key = keys[i]
                    val dx = (key.centerX - x) / key.width
                    val dy = (key.centerY - y) / key.height
                    val dSq = dx * dx + dy * dy

                    if (dSq < bestDists[k - 1]) {
                        var pos = k - 1
                        while (pos > 0 && dSq < bestDists[pos - 1]) {
                            bestDists[pos] = bestDists[pos - 1]
                            bestCodes[pos] = bestCodes[pos - 1]
                            pos--
                        }
                        bestDists[pos] = dSq
                        bestCodes[pos] = key.code
                    }
                }
                return bestCodes
            }
        }

        init {
            val groupedWords = HashMap<Long, ArrayList<String>>(1024)
            val groupedStraight = HashMap<Long, ArrayList<Float>>(1024)
            val groupedLoop = HashMap<Long, ArrayList<Float>>(1024)

            for (word in words) {
                var firstCode = -1
                var lastCode = -1
                var prevCode = -1
                var hasPoint = false
                var prevX = 0f
                var prevY = 0f
                var prevLoopX = 0f
                var prevLoopY = 0f
                var straightLen = 0f
                var loopLen = 0f

                for (ci in word.indices) {
                    val codes = resolveKeyCodesForChar(word[ci], keysByCharacter)
                    for (code in codes) {
                        val key = keysByCharacter[code] ?: continue
                        if (!hasPoint) {
                            firstCode = code
                            lastCode = code
                            prevCode = code
                            prevX = key.centerX
                            prevY = key.centerY
                            prevLoopX = key.centerX
                            prevLoopY = key.centerY
                            hasPoint = true
                        } else if (code == prevCode) {
                            val qx = key.width * 0.25f
                            val qy = key.height * 0.25f
                            val p1x = key.centerX + qx
                            val p1y = key.centerY + qy
                            val p4x = key.centerX - qx
                            val p4y = key.centerY + qy
                            loopLen += Gesture.distance(prevLoopX, prevLoopY, p1x, p1y) +
                                key.height * 0.5f +
                                key.width * 0.5f +
                                key.height * 0.5f
                            prevLoopX = p4x
                            prevLoopY = p4y
                            lastCode = code
                        } else {
                            straightLen += Gesture.distance(prevX, prevY, key.centerX, key.centerY)
                            loopLen += Gesture.distance(prevLoopX, prevLoopY, key.centerX, key.centerY)
                            prevX = key.centerX
                            prevY = key.centerY
                            prevLoopX = key.centerX
                            prevLoopY = key.centerY
                            prevCode = code
                            lastCode = code
                        }
                    }
                }
                if (!hasPoint) continue

                val packed = packKeyPair(firstCode, lastCode)
                groupedWords.getOrPut(packed) { ArrayList() }.add(word)
                groupedStraight.getOrPut(packed) { ArrayList() }.add(straightLen)
                groupedLoop.getOrPut(packed) { ArrayList() }.add(loopLen)
            }

            wordTree = HashMap(groupedWords.size * 2)
            for ((packed, wList) in groupedWords) {
                val sList = groupedStraight[packed]!!
                val lList = groupedLoop[packed]!!
                val n = wList.size
                // Order each bucket by descending frequency so branch-and-bound establishes
                // a tight top-K cutoff in the first ~24 candidates.
                val order = Array(n) { it }
                val freqs = DoubleArray(n) { frequencyProvider(wList[it]) }
                order.sortByDescending { freqs[it] }
                val wArr = Array(n) { wList[order[it]] }
                val sArr = FloatArray(n) { sList[order[it]] }
                val lArr = FloatArray(n) { lList[order[it]] }
                wordTree[packed] = WordBucket(wArr, sArr, lArr)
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
                // First pass: count exact point counts so we allocate tiny tight arrays instead of 500-float buffers
                var straightCount = 0
                var loopCount = 0
                var prevCode = -1
                var hasLoops = false
                for (ci in word.indices) {
                    val keyCodes = resolveKeyCodesForChar(word[ci], keysByCharacter)
                    for (code in keyCodes) {
                        if (keysByCharacter[code] == null) continue
                        straightCount++
                        if (prevCode == code) {
                            loopCount += 4
                            hasLoops = true
                        } else {
                            loopCount++
                        }
                        prevCode = code
                    }
                }
                if (straightCount == 0) return emptyList()

                val idealGesture = Gesture(FloatArray(straightCount), FloatArray(straightCount), 0)
                val idealGestureWithLoops = if (hasLoops) {
                    Gesture(FloatArray(loopCount), FloatArray(loopCount), 0)
                } else {
                    null
                }
                var previousKeyCode = -1

                for (ci in word.indices) {
                    val keyCodes = resolveKeyCodesForChar(word[ci], keysByCharacter)
                    for (code in keyCodes) {
                        val key = keysByCharacter[code] ?: continue
                        if (previousKeyCode == code) {
                            idealGestureWithLoops?.let { loopG ->
                                val qx = key.width * 0.25f
                                val qy = key.height * 0.25f
                                loopG.addPoint(key.centerX + qx, key.centerY + qy)
                                loopG.addPoint(key.centerX + qx, key.centerY - qy)
                                loopG.addPoint(key.centerX - qx, key.centerY - qy)
                                loopG.addPoint(key.centerX - qx, key.centerY + qy)
                            }
                            idealGesture.addPoint(key.centerX, key.centerY)
                        } else {
                            idealGesture.addPoint(key.centerX, key.centerY)
                            idealGestureWithLoops?.addPoint(key.centerX, key.centerY)
                        }
                        previousKeyCode = code
                    }
                }
                return if (idealGestureWithLoops != null) {
                    listOf(idealGesture, idealGestureWithLoops)
                } else {
                    listOf(idealGesture)
                }
            }

            fun distance(x1: Float, y1: Float, x2: Float, y2: Float): Float {
                return hypot(x1 - x2, y1 - y2)
            }
        }

        val isEmpty: Boolean
            get() = size == 0

        val pointCount: Int
            get() = size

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
         * Exact arc-length linear interpolation along the polyline into [numPoints] evenly spaced samples.
         * Point `0` is always the exact start point and point `numPoints - 1` is always the exact end point.
         */
        fun resample(numPoints: Int): Gesture {
            val resampled = Gesture(FloatArray(numPoints), FloatArray(numPoints), 0)
            if (size == 0 || numPoints <= 0) return resampled

            val totalLength = getLength()
            if (size == 1 || totalLength <= 1e-5f || numPoints == 1) {
                for (i in 0 until numPoints) {
                    resampled.addPoint(xs[0], ys[0])
                }
                return resampled
            }

            val step = totalLength / (numPoints - 1)
            resampled.addPoint(xs[0], ys[0])

            var segIdx = 0
            var segStartDist = 0f
            var segLen = distance(xs[0], ys[0], xs[1], ys[1])

            for (k in 1 until numPoints - 1) {
                val targetDist = step * k
                while (segIdx < size - 2 && segStartDist + segLen < targetDist) {
                    segStartDist += segLen
                    segIdx++
                    segLen = distance(xs[segIdx], ys[segIdx], xs[segIdx + 1], ys[segIdx + 1])
                }
                val t = if (segLen > 1e-6f) ((targetDist - segStartDist) / segLen).coerceIn(0f, 1f) else 0f
                val px = xs[segIdx] + (xs[segIdx + 1] - xs[segIdx]) * t
                val py = ys[segIdx] + (ys[segIdx + 1] - ys[segIdx]) * t
                resampled.addPoint(px, py)
            }
            resampled.addPoint(xs[size - 1], ys[size - 1])
            return resampled
        }

        fun normalizeByBoxSide(): Gesture {
            val normalizedGesture = Gesture(FloatArray(size), FloatArray(size), 0)
            if (size == 0) return normalizedGesture

            var maxX = Float.NEGATIVE_INFINITY
            var maxY = Float.NEGATIVE_INFINITY
            var minX = Float.POSITIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY

            for (i in 0 until size) {
                val x = xs[i]
                val y = ys[i]
                if (x > maxX) maxX = x
                if (y > maxY) maxY = y
                if (x < minX) minX = x
                if (y < minY) minY = y
            }

            val width = maxX - minX
            val height = maxY - minY
            val longestSide = max(max(width, height), 1e-5f)
            val invSide = 1f / longestSide
            val centerX = (minX + maxX) * 0.5f
            val centerY = (minY + maxY) * 0.5f

            for (i in 0 until size) {
                normalizedGesture.addPoint(
                    (xs[i] - centerX) * invSide,
                    (ys[i] - centerY) * invSide,
                )
            }

            return normalizedGesture
        }

        fun getFirstX(): Float = if (size > 0) xs[0] else 0f
        fun getFirstY(): Float = if (size > 0) ys[0] else 0f
        fun getLastX(): Float = if (size > 0) xs[size - 1] else 0f
        fun getLastY(): Float = if (size > 0) ys[size - 1] else 0f

        fun getLength(): Float {
            if (cachedLength >= 0f) return cachedLength
            var length = 0f
            for (i in 1 until size) {
                length += distance(xs[i - 1], ys[i - 1], xs[i], ys[i])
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
