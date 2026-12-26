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

package dev.patrickgold.florisboard.ime.nlp

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Per-term log-likelihood score decomposition for a single glide candidate.
 */
data class ScoredCandidateTrace(
    val word: String,
    val totalScore: Float,
    val shapeTerm: Float,
    val locTerm: Float,
    val extremityTerm: Float,
    val lengthTerm: Float,
    val coverageTerm: Float,
    val turnTerm: Float,
    val freqTerm: Float,
    val lmBoostTerm: Float,
    val llmBoostTerm: Float = 0f,
    val acronymPenalty: Float,
) {
    /** Sum of geometric alignment terms (shape + location + start/end + length + key coverage). */
    val geometryTerm: Float
        get() = shapeTerm + locTerm + extremityTerm + lengthTerm + coverageTerm
}

/**
 * Full diagnostic trace for a single glide classification pass.
 */
data class GlideSwipeTrace(
    val timestampMs: Long,
    val prevPrevWord: String?,
    val prevWord: String?,
    val rawPointCount: Int,
    val pathLengthInRadii: Float,
    val turningPointCount: Int,
    val prunedCandidateCount: Int,
    val inferenceTimeMs: Float,
    val topCandidates: List<ScoredCandidateTrace>,
    val isCommit: Boolean,
)

/**
 * Diagnostic trace for a tap-typing suggestion or next-word prediction query.
 */
data class TapQueryTrace(
    val timestampMs: Long,
    val input: String,
    val prevPrevWord: String?,
    val prevWord: String?,
    val isNextWordMode: Boolean,
    val inferenceTimeMs: Float,
    val topResults: List<String>,
)

/**
 * Shadow A/B comparison event contrasting N-gram #1 vs. LLM #1 on the exact same swipe.
 */
data class ShadowAbEntry(
    val timestampMs: Long,
    val context: String,
    val ngramTop1: String,
    val llmTop1: String,
    val agreed: Boolean,
    val llmEvalMs: Float,
)

/**
 * Immutable snapshot of live session telemetry for the Inference Lab screen and live HUD overlay.
 */
data class SessionStatsSnapshot(
    val lastGlide: GlideSwipeTrace? = null,
    val recentGlides: List<GlideSwipeTrace> = emptyList(),
    val lastTap: TapQueryTrace? = null,
    val recentTapLatenciesMs: List<Float> = emptyList(),
    val recentLlmEvalLatenciesMs: List<Float> = emptyList(),
    val totalGlideCommits: Int = 0,
    val totalGlideBackspaces: Int = 0,
    val totalSmartbarReplacements: Int = 0,
    val totalNextWordAccepts: Int = 0,
    val totalTapQueries: Int = 0,
    val shadowTotal: Int = 0,
    val shadowAgreed: Int = 0,
    val recentShadowDisagreements: List<ShadowAbEntry> = emptyList(),
) {
    val avgGlideMs: Float
        get() = if (recentGlides.isEmpty()) 0f else recentGlides.sumOf { it.inferenceTimeMs.toDouble() }.toFloat() / recentGlides.size

    val p95GlideMs: Float
        get() = percentile(recentGlides.map { it.inferenceTimeMs }, 0.95f)

    val avgPrunedCandidates: Float
        get() = if (recentGlides.isEmpty()) 0f else recentGlides.sumOf { it.prunedCandidateCount }.toFloat() / recentGlides.size

    val avgTapMs: Float
        get() = if (recentTapLatenciesMs.isEmpty()) 0f else recentTapLatenciesMs.sum() / recentTapLatenciesMs.size

    val p95TapMs: Float
        get() = percentile(recentTapLatenciesMs, 0.95f)

    val avgLlmEvalMs: Float
        get() = if (recentLlmEvalLatenciesMs.isEmpty()) 0f else recentLlmEvalLatenciesMs.sum() / recentLlmEvalLatenciesMs.size

    val p95LlmEvalMs: Float
        get() = percentile(recentLlmEvalLatenciesMs, 0.95f)

    val shadowAgreementPct: Float?
        get() = if (shadowTotal <= 0) null else 100f * shadowAgreed / shadowTotal.toFloat()

    /**
     * Real-world Top-1 glide retention rate for this session:
     * percentage of committed swipes NOT immediately backspaced or replaced via Smartbar.
     */
    val glideRetentionRatePct: Float?
        get() {
            if (totalGlideCommits <= 0) return null
            val corrected = (totalGlideBackspaces + totalSmartbarReplacements).coerceAtMost(totalGlideCommits)
            return 100f * (totalGlideCommits - corrected) / totalGlideCommits.toFloat()
        }

    private fun percentile(values: List<Float>, p: Float): Float {
        if (values.isEmpty()) return 0f
        val sorted = values.sorted()
        val idx = ((sorted.size - 1) * p).toInt().coerceIn(0, sorted.lastIndex)
        return sorted[idx]
    }
}

/**
 * Thread-safe, bounded ring-buffer store for live glide & tap inference telemetry.
 */
object InferenceDiagnostics {
    private const val MAX_RECENT_GLIDES = 30
    private const val MAX_RECENT_TAPS = 60
    private const val MAX_RECENT_LLM_EVALS = 60
    private const val MAX_SHADOW_DISAGREEMENTS = 15

    private val lock = Any()
    private val recentGlides = ArrayDeque<GlideSwipeTrace>(MAX_RECENT_GLIDES + 1)
    private val recentTapLatencies = ArrayDeque<Float>(MAX_RECENT_TAPS + 1)
    private val recentLlmEvalLatencies = ArrayDeque<Float>(MAX_RECENT_LLM_EVALS + 1)
    private val recentShadowDisagreements = ArrayDeque<ShadowAbEntry>(MAX_SHADOW_DISAGREEMENTS + 1)

    private var lastGlide: GlideSwipeTrace? = null
    private var lastTap: TapQueryTrace? = null
    private var totalGlideCommits = 0
    private var totalGlideBackspaces = 0
    private var totalSmartbarReplacements = 0
    private var totalNextWordAccepts = 0
    private var totalTapQueries = 0
    private var shadowTotal = 0
    private var shadowAgreed = 0

    private val _statsFlow = MutableStateFlow(SessionStatsSnapshot())
    val statsFlow: StateFlow<SessionStatsSnapshot> = _statsFlow.asStateFlow()

    fun recordGlideTrace(trace: GlideSwipeTrace) {
        synchronized(lock) {
            lastGlide = trace
            if (trace.isCommit) {
                if (recentGlides.size >= MAX_RECENT_GLIDES) {
                    recentGlides.removeFirst()
                }
                recentGlides.addLast(trace)
            }
            publishLocked()
        }
    }

    fun recordTapTrace(trace: TapQueryTrace) {
        synchronized(lock) {
            lastTap = trace
            totalTapQueries++
            if (recentTapLatencies.size >= MAX_RECENT_TAPS) {
                recentTapLatencies.removeFirst()
            }
            recentTapLatencies.addLast(trace.inferenceTimeMs)
            publishLocked()
        }
    }

    fun recordGlideCommit() {
        synchronized(lock) {
            totalGlideCommits++
            publishLocked()
        }
    }

    fun recordGlideBackspaceUndo() {
        synchronized(lock) {
            totalGlideBackspaces++
            publishLocked()
        }
    }

    fun recordSmartbarGlideReplacement() {
        synchronized(lock) {
            totalSmartbarReplacements++
            publishLocked()
        }
    }

    fun recordNextWordAccepted() {
        synchronized(lock) {
            totalNextWordAccepts++
            publishLocked()
        }
    }

    fun recordLlmEvalLatency(ms: Float) {
        synchronized(lock) {
            if (recentLlmEvalLatencies.size >= MAX_RECENT_LLM_EVALS) {
                recentLlmEvalLatencies.removeFirst()
            }
            recentLlmEvalLatencies.addLast(ms)
            publishLocked()
        }
    }

    fun recordShadowAb(entry: ShadowAbEntry) {
        synchronized(lock) {
            shadowTotal++
            if (entry.agreed) {
                shadowAgreed++
            } else {
                if (recentShadowDisagreements.size >= MAX_SHADOW_DISAGREEMENTS) {
                    recentShadowDisagreements.removeFirst()
                }
                recentShadowDisagreements.addLast(entry)
            }
            publishLocked()
        }
    }

    fun resetSessionStats() {
        synchronized(lock) {
            recentGlides.clear()
            recentTapLatencies.clear()
            recentLlmEvalLatencies.clear()
            recentShadowDisagreements.clear()
            lastGlide = null
            lastTap = null
            totalGlideCommits = 0
            totalGlideBackspaces = 0
            totalSmartbarReplacements = 0
            totalNextWordAccepts = 0
            totalTapQueries = 0
            shadowTotal = 0
            shadowAgreed = 0
            publishLocked()
        }
    }

    private fun publishLocked() {
        _statsFlow.value = SessionStatsSnapshot(
            lastGlide = lastGlide,
            recentGlides = recentGlides.toList().asReversed(),
            lastTap = lastTap,
            recentTapLatenciesMs = recentTapLatencies.toList(),
            recentLlmEvalLatenciesMs = recentLlmEvalLatencies.toList(),
            totalGlideCommits = totalGlideCommits,
            totalGlideBackspaces = totalGlideBackspaces,
            totalSmartbarReplacements = totalSmartbarReplacements,
            totalNextWordAccepts = totalNextWordAccepts,
            totalTapQueries = totalTapQueries,
            shadowTotal = shadowTotal,
            shadowAgreed = shadowAgreed,
            recentShadowDisagreements = recentShadowDisagreements.toList().asReversed(),
        )
    }
}
