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

enum class ShadowAbOutcome(val shortLabel: String) {
    PENDING("PENDING"),
    NGRAM_KEPT("NGRAM"),
    LLM_WIN("LLM WIN"),
    BOTH_WRONG("BOTH WRONG"),
}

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
    val outcome: ShadowAbOutcome = ShadowAbOutcome.PENDING,
    val userFinalWord: String? = null,
)

/**
 * Summary of an on-device repeatable LLM benchmark run.
 */
data class BenchmarkSummary(
    val timestampMs: Long,
    val modelLabel: String,
    val threads: Int,
    val loadMs: Float,
    val coldPrefillAvgMs: Float,
    val incEvalAvgMs: Float,
    val incEvalP95Ms: Float,
    val scoreWordsAvgUs: Float,
    val kvReusePct: Float,
    val cpuMsPerWord: Float,
    val memory: MemorySnapshot,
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
    val recentPrefillLatenciesMs: List<Float> = emptyList(),
    val recentIncEvalLatenciesMs: List<Float> = emptyList(),
    val recentScoreWordsUs: List<Float> = emptyList(),
    val recentEvalCpuMs: List<Float> = emptyList(),
    val totalGlideCommits: Int = 0,
    val totalGlideBackspaces: Int = 0,
    val totalSmartbarReplacements: Int = 0,
    val totalNextWordAccepts: Int = 0,
    val totalTapQueries: Int = 0,
    val llmWarmHits: Int = 0,
    val llmWarmMisses: Int = 0,
    val llmTotalTokens: Long = 0L,
    val llmReusedTokens: Long = 0L,
    val llmEvaluatedTokens: Long = 0L,
    val shadowTotal: Int = 0,
    val shadowAgreed: Int = 0,
    val shadowNgramKept: Int = 0,
    val shadowLlmWins: Int = 0,
    val shadowBothWrong: Int = 0,
    val recentShadowDisagreements: List<ShadowAbEntry> = emptyList(),
    val baselineMemory: MemorySnapshot? = null,
    val latestMemory: MemorySnapshot? = null,
    val trimMemoryCount: Int = 0,
    val lastTrimLevel: Int? = null,
    val benchmarkHistory: List<BenchmarkSummary> = emptyList(),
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

    val avgPrefillMs: Float
        get() = if (recentPrefillLatenciesMs.isEmpty()) 0f else recentPrefillLatenciesMs.sum() / recentPrefillLatenciesMs.size

    val avgIncEvalMs: Float
        get() = if (recentIncEvalLatenciesMs.isEmpty()) 0f else recentIncEvalLatenciesMs.sum() / recentIncEvalLatenciesMs.size

    val p95IncEvalMs: Float
        get() = percentile(recentIncEvalLatenciesMs, 0.95f)

    val avgScoreWordsUs: Float
        get() = if (recentScoreWordsUs.isEmpty()) 0f else recentScoreWordsUs.sum() / recentScoreWordsUs.size

    val avgEvalCpuMs: Float
        get() = if (recentEvalCpuMs.isEmpty()) 0f else recentEvalCpuMs.sum() / recentEvalCpuMs.size

    val llmWarmHitRatePct: Float?
        get() {
            val total = llmWarmHits + llmWarmMisses
            return if (total <= 0) null else 100f * llmWarmHits / total.toFloat()
        }

    val kvCacheReusePct: Float?
        get() = if (llmTotalTokens <= 0L) null else 100f * llmReusedTokens / llmTotalTokens.toFloat()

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
 * Thread-safe, bounded ring-buffer store for live glide, tap, LLM, memory, and Shadow A/B telemetry.
 */
object InferenceDiagnostics {
    private const val MAX_RECENT_GLIDES = 30
    private const val MAX_RECENT_TAPS = 60
    private const val MAX_RECENT_LLM_EVALS = 60
    private const val MAX_SHADOW_DISAGREEMENTS = 20
    private const val MAX_BENCHMARKS = 8

    private val lock = Any()
    private val recentGlides = ArrayDeque<GlideSwipeTrace>(MAX_RECENT_GLIDES + 1)
    private val recentTapLatencies = ArrayDeque<Float>(MAX_RECENT_TAPS + 1)
    private val recentLlmEvalLatencies = ArrayDeque<Float>(MAX_RECENT_LLM_EVALS + 1)
    private val recentPrefillLatencies = ArrayDeque<Float>(MAX_RECENT_LLM_EVALS + 1)
    private val recentIncEvalLatencies = ArrayDeque<Float>(MAX_RECENT_LLM_EVALS + 1)
    private val recentScoreWordsUs = ArrayDeque<Float>(MAX_RECENT_LLM_EVALS + 1)
    private val recentEvalCpuMs = ArrayDeque<Float>(MAX_RECENT_LLM_EVALS + 1)
    private val recentShadowDisagreements = ArrayDeque<ShadowAbEntry>(MAX_SHADOW_DISAGREEMENTS + 1)
    private val benchmarkHistory = ArrayList<BenchmarkSummary>(MAX_BENCHMARKS)

    private var lastGlide: GlideSwipeTrace? = null
    private var lastTap: TapQueryTrace? = null
    private var totalGlideCommits = 0
    private var totalGlideBackspaces = 0
    private var totalSmartbarReplacements = 0
    private var totalNextWordAccepts = 0
    private var totalTapQueries = 0
    private var llmWarmHits = 0
    private var llmWarmMisses = 0
    private var llmTotalTokens = 0L
    private var llmReusedTokens = 0L
    private var llmEvaluatedTokens = 0L
    private var shadowTotal = 0
    private var shadowAgreed = 0
    private var shadowNgramKept = 0
    private var shadowLlmWins = 0
    private var shadowBothWrong = 0

    // Tracks pending Shadow A/B disagreement until user either keeps it, replaces via Smartbar,
    // or backspaces and re-types/re-glides the intended word.
    private var pendingDisagreement: ShadowAbEntry? = null
    private var awaitingReplacementDisagreement: ShadowAbEntry? = null

    private var baselineMemory: MemorySnapshot? = null
    private var latestMemory: MemorySnapshot? = null
    private var trimMemoryCount = 0
    private var lastTrimLevel: Int? = null

    private val _statsFlow = MutableStateFlow(SessionStatsSnapshot())
    val statsFlow: StateFlow<SessionStatsSnapshot> = _statsFlow.asStateFlow()

    fun captureBaselineMemoryIfUnset(): MemorySnapshot {
        val snap = PerfLogger.sampleMemory()
        synchronized(lock) {
            if (baselineMemory == null) {
                baselineMemory = snap
            }
            latestMemory = snap
            publishLocked()
        }
        return snap
    }

    fun recordMemorySample(reason: String, snapshot: MemorySnapshot = PerfLogger.sampleMemory()): MemorySnapshot {
        synchronized(lock) {
            if (baselineMemory == null && reason == "baseline") {
                baselineMemory = snapshot
            }
            latestMemory = snapshot
            publishLocked()
        }
        PerfLogger.logEvent(
            event = "mem_sample",
            fields = mapOf(
                "reason" to reason,
                "pss_mb" to snapshot.pssMb,
                "vm_rss_mb" to snapshot.vmRssMb,
                "rss_anon_mb" to snapshot.rssAnonMb,
                "rss_file_mb" to snapshot.rssFileMb,
                "native_heap_mb" to snapshot.nativeHeapMb,
                "jvm_heap_mb" to snapshot.jvmHeapMb,
                "cpu_ms" to snapshot.cpuTimeMs,
                "thermal" to snapshot.thermalStatus,
            ),
        )
        return snapshot
    }

    fun recordTrimMemory(level: Int) {
        val snap = PerfLogger.sampleMemory()
        synchronized(lock) {
            trimMemoryCount++
            lastTrimLevel = level
            latestMemory = snap
            publishLocked()
        }
        PerfLogger.logEvent(
            event = "trim_memory",
            fields = mapOf(
                "level" to level,
                "pss_mb" to snap.pssMb,
                "rss_anon_mb" to snap.rssAnonMb,
                "rss_file_mb" to snap.rssFileMb,
            ),
        )
    }

    fun recordGlideTrace(trace: GlideSwipeTrace) {
        var shouldSampleMem = false
        synchronized(lock) {
            lastGlide = trace
            if (trace.isCommit) {
                appendBounded(recentGlides, trace, MAX_RECENT_GLIDES)
                shouldSampleMem = (recentGlides.size % 10 == 0)
            }
            publishLocked()
        }
        if (trace.isCommit) {
            val top1 = trace.topCandidates.getOrNull(0)
            val top2 = trace.topCandidates.getOrNull(1)
            val fields = mutableMapOf<String, Any?>(
                "glide_ms" to trace.inferenceTimeMs,
                "pruned_cands" to trace.prunedCandidateCount,
                "pts" to trace.rawPointCount,
                "turns" to trace.turningPointCount,
                "top1_score" to top1?.totalScore,
                "margin" to if (top1 != null && top2 != null) top1.totalScore - top2.totalScore else null,
                "llm_boost" to top1?.llmBoostTerm,
                "lm_boost" to top1?.lmBoostTerm,
            )
            if (PerfLogger.includeText && top1 != null) {
                fields["top1"] = top1.word
                if (top2 != null) fields["top2"] = top2.word
            }
            PerfLogger.logEvent("swipe", fields)
            if (shouldSampleMem) {
                recordMemorySample("periodic_10_swipes")
            }
        }
    }

    fun recordTapTrace(trace: TapQueryTrace) {
        synchronized(lock) {
            lastTap = trace
            totalTapQueries++
            appendBounded(recentTapLatencies, trace.inferenceTimeMs, MAX_RECENT_TAPS)
            publishLocked()
        }
        if (trace.isNextWordMode) {
            PerfLogger.logEvent(
                event = "next_word",
                fields = mapOf(
                    "latency_ms" to trace.inferenceTimeMs,
                    "result_count" to trace.topResults.size,
                ),
            )
        }
    }

    fun recordGlideCommit(committedWord: String? = null) {
        var resolved: ShadowAbEntry? = null
        synchronized(lock) {
            totalGlideCommits++
            val awaiting = awaitingReplacementDisagreement
            if (awaiting != null && committedWord != null) {
                val outcome = if (committedWord.equals(awaiting.llmTop1, ignoreCase = true)) {
                    ShadowAbOutcome.LLM_WIN
                } else {
                    ShadowAbOutcome.BOTH_WRONG
                }
                resolved = resolveDisagreementLocked(awaiting, outcome, committedWord)
                awaitingReplacementDisagreement = null
            } else {
                val pending = pendingDisagreement
                if (pending != null) {
                    resolved = resolveDisagreementLocked(pending, ShadowAbOutcome.NGRAM_KEPT, pending.ngramTop1)
                    pendingDisagreement = null
                }
            }
            publishLocked()
        }
        resolved?.let { logAbOutcome(it) }
    }

    fun recordGlideBackspaceUndo(rejectedWord: String? = null) {
        synchronized(lock) {
            totalGlideBackspaces++
            val pending = pendingDisagreement
            if (pending != null && (rejectedWord == null || pending.ngramTop1.equals(rejectedWord, ignoreCase = true))) {
                awaitingReplacementDisagreement = pending
                pendingDisagreement = null
            }
            publishLocked()
        }
    }

    fun recordSmartbarGlideReplacement(wrongWord: String? = null, replacementWord: String? = null) {
        var resolved: ShadowAbEntry? = null
        synchronized(lock) {
            totalSmartbarReplacements++
            val pending = pendingDisagreement
            if (pending != null && (wrongWord == null || pending.ngramTop1.equals(wrongWord, ignoreCase = true))) {
                val outcome = if (replacementWord != null && replacementWord.equals(pending.llmTop1, ignoreCase = true)) {
                    ShadowAbOutcome.LLM_WIN
                } else {
                    ShadowAbOutcome.BOTH_WRONG
                }
                resolved = resolveDisagreementLocked(pending, outcome, replacementWord)
                pendingDisagreement = null
            }
            publishLocked()
        }
        resolved?.let { logAbOutcome(it) }
    }

    fun recordManualWordCommitted(word: String) {
        var resolved: ShadowAbEntry? = null
        synchronized(lock) {
            val awaiting = awaitingReplacementDisagreement
            if (awaiting != null) {
                val outcome = if (word.equals(awaiting.llmTop1, ignoreCase = true)) {
                    ShadowAbOutcome.LLM_WIN
                } else {
                    ShadowAbOutcome.BOTH_WRONG
                }
                resolved = resolveDisagreementLocked(awaiting, outcome, word)
                awaitingReplacementDisagreement = null
            } else {
                val pending = pendingDisagreement
                if (pending != null) {
                    resolved = resolveDisagreementLocked(pending, ShadowAbOutcome.NGRAM_KEPT, pending.ngramTop1)
                    pendingDisagreement = null
                }
            }
            publishLocked()
        }
        resolved?.let { logAbOutcome(it) }
    }

    fun recordNextWordAccepted() {
        synchronized(lock) {
            totalNextWordAccepts++
            publishLocked()
        }
    }

    fun recordLlmEvalLatency(
        ms: Float,
        totalTokens: Int = 0,
        reusedTokens: Int = 0,
        evaluatedTokens: Int = 0,
        cpuDeltaMs: Float = 0f,
    ) {
        val isColdPrefill = totalTokens > 0 && reusedTokens == 0 && evaluatedTokens > 4
        synchronized(lock) {
            appendBounded(recentLlmEvalLatencies, ms, MAX_RECENT_LLM_EVALS)
            if (isColdPrefill) {
                appendBounded(recentPrefillLatencies, ms, MAX_RECENT_LLM_EVALS)
            } else {
                appendBounded(recentIncEvalLatencies, ms, MAX_RECENT_LLM_EVALS)
            }
            if (cpuDeltaMs >= 0f) {
                appendBounded(recentEvalCpuMs, cpuDeltaMs, MAX_RECENT_LLM_EVALS)
            }
            if (totalTokens > 0) {
                llmTotalTokens += totalTokens.toLong()
                llmReusedTokens += reusedTokens.toLong()
                llmEvaluatedTokens += evaluatedTokens.toLong()
            }
            publishLocked()
        }
        PerfLogger.logEvent(
            event = "llm_eval",
            fields = mapOf(
                "eval_ms" to ms,
                "cpu_ms" to cpuDeltaMs,
                "total_toks" to totalTokens,
                "reused_toks" to reusedTokens,
                "eval_toks" to evaluatedTokens,
                "is_prefill" to isColdPrefill,
            ),
        )
    }

    fun recordLlmWarmLookup(hit: Boolean, scoreWordsUs: Float = 0f) {
        synchronized(lock) {
            if (hit) {
                llmWarmHits++
                if (scoreWordsUs > 0f) {
                    appendBounded(recentScoreWordsUs, scoreWordsUs, MAX_RECENT_LLM_EVALS)
                }
            } else {
                llmWarmMisses++
            }
            publishLocked()
        }
    }

    fun recordShadowAb(entry: ShadowAbEntry) {
        synchronized(lock) {
            shadowTotal++
            if (entry.agreed) {
                shadowAgreed++
            } else {
                appendBounded(recentShadowDisagreements, entry, MAX_SHADOW_DISAGREEMENTS)
                pendingDisagreement = entry
            }
            publishLocked()
        }
        val fields = mutableMapOf<String, Any?>(
            "agreed" to entry.agreed,
            "llm_eval_ms" to entry.llmEvalMs,
        )
        if (PerfLogger.includeText) {
            fields["ngram_top1"] = entry.ngramTop1
            fields["llm_top1"] = entry.llmTop1
            fields["ctx"] = entry.context
        }
        PerfLogger.logEvent("shadow_ab", fields)
    }

    fun recordBenchmarkResult(summary: BenchmarkSummary) {
        synchronized(lock) {
            benchmarkHistory.add(0, summary)
            if (benchmarkHistory.size > MAX_BENCHMARKS) {
                benchmarkHistory.removeAt(benchmarkHistory.lastIndex)
            }
            latestMemory = summary.memory
            publishLocked()
        }
        PerfLogger.logEvent(
            event = "benchmark",
            model = summary.modelLabel,
            threads = summary.threads,
            fields = mapOf(
                "load_ms" to summary.loadMs,
                "prefill_avg_ms" to summary.coldPrefillAvgMs,
                "inc_avg_ms" to summary.incEvalAvgMs,
                "inc_p95_ms" to summary.incEvalP95Ms,
                "score_us" to summary.scoreWordsAvgUs,
                "kv_reuse_pct" to summary.kvReusePct,
                "cpu_ms_per_word" to summary.cpuMsPerWord,
                "pss_mb" to summary.memory.pssMb,
                "vm_rss_mb" to summary.memory.vmRssMb,
                "rss_anon_mb" to summary.memory.rssAnonMb,
                "rss_file_mb" to summary.memory.rssFileMb,
                "thermal" to summary.memory.thermalStatus,
            ),
        )
    }

    fun resetSessionStats() {
        synchronized(lock) {
            recentGlides.clear()
            recentTapLatencies.clear()
            recentLlmEvalLatencies.clear()
            recentPrefillLatencies.clear()
            recentIncEvalLatencies.clear()
            recentScoreWordsUs.clear()
            recentEvalCpuMs.clear()
            recentShadowDisagreements.clear()
            lastGlide = null
            lastTap = null
            totalGlideCommits = 0
            totalGlideBackspaces = 0
            totalSmartbarReplacements = 0
            totalNextWordAccepts = 0
            totalTapQueries = 0
            llmWarmHits = 0
            llmWarmMisses = 0
            llmTotalTokens = 0L
            llmReusedTokens = 0L
            llmEvaluatedTokens = 0L
            shadowTotal = 0
            shadowAgreed = 0
            shadowNgramKept = 0
            shadowLlmWins = 0
            shadowBothWrong = 0
            pendingDisagreement = null
            awaitingReplacementDisagreement = null
            trimMemoryCount = 0
            lastTrimLevel = null
            publishLocked()
        }
    }

    private fun resolveDisagreementLocked(
        target: ShadowAbEntry,
        outcome: ShadowAbOutcome,
        finalWord: String?,
    ): ShadowAbEntry {
        when (outcome) {
            ShadowAbOutcome.NGRAM_KEPT -> shadowNgramKept++
            ShadowAbOutcome.LLM_WIN -> shadowLlmWins++
            ShadowAbOutcome.BOTH_WRONG -> shadowBothWrong++
            ShadowAbOutcome.PENDING -> {}
        }
        val updated = target.copy(outcome = outcome, userFinalWord = finalWord)
        for (i in recentShadowDisagreements.indices) {
            val item = recentShadowDisagreements[i]
            if (item.timestampMs == target.timestampMs && item.ngramTop1 == target.ngramTop1) {
                recentShadowDisagreements[i] = updated
                break
            }
        }
        return updated
    }

    private fun logAbOutcome(entry: ShadowAbEntry) {
        val fields = mutableMapOf<String, Any?>(
            "outcome" to entry.outcome.name,
            "llm_eval_ms" to entry.llmEvalMs,
        )
        if (PerfLogger.includeText) {
            fields["ngram_top1"] = entry.ngramTop1
            fields["llm_top1"] = entry.llmTop1
            fields["user_final"] = entry.userFinalWord
        }
        PerfLogger.logEvent("ab_outcome", fields)
    }

    private fun <T> appendBounded(deque: ArrayDeque<T>, item: T, max: Int) {
        if (deque.size >= max) {
            deque.removeFirst()
        }
        deque.addLast(item)
    }

    private fun publishLocked() {
        _statsFlow.value = SessionStatsSnapshot(
            lastGlide = lastGlide,
            recentGlides = recentGlides.toList().asReversed(),
            lastTap = lastTap,
            recentTapLatenciesMs = recentTapLatencies.toList(),
            recentLlmEvalLatenciesMs = recentLlmEvalLatencies.toList(),
            recentPrefillLatenciesMs = recentPrefillLatencies.toList(),
            recentIncEvalLatenciesMs = recentIncEvalLatencies.toList(),
            recentScoreWordsUs = recentScoreWordsUs.toList(),
            recentEvalCpuMs = recentEvalCpuMs.toList(),
            totalGlideCommits = totalGlideCommits,
            totalGlideBackspaces = totalGlideBackspaces,
            totalSmartbarReplacements = totalSmartbarReplacements,
            totalNextWordAccepts = totalNextWordAccepts,
            totalTapQueries = totalTapQueries,
            llmWarmHits = llmWarmHits,
            llmWarmMisses = llmWarmMisses,
            llmTotalTokens = llmTotalTokens,
            llmReusedTokens = llmReusedTokens,
            llmEvaluatedTokens = llmEvaluatedTokens,
            shadowTotal = shadowTotal,
            shadowAgreed = shadowAgreed,
            shadowNgramKept = shadowNgramKept,
            shadowLlmWins = shadowLlmWins,
            shadowBothWrong = shadowBothWrong,
            recentShadowDisagreements = recentShadowDisagreements.toList().asReversed(),
            baselineMemory = baselineMemory,
            latestMemory = latestMemory,
            trimMemoryCount = trimMemoryCount,
            lastTrimLevel = lastTrimLevel,
            benchmarkHistory = benchmarkHistory.toList(),
        )
    }
}
