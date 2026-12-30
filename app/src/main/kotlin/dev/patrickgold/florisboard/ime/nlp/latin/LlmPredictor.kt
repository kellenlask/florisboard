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

import android.content.Context
import android.net.Uri
import android.os.Process
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.nlp.BenchmarkSummary
import dev.patrickgold.florisboard.ime.nlp.InferenceDiagnostics
import dev.patrickgold.florisboard.ime.nlp.PerfLogger
import dev.patrickgold.florisboard.lib.devtools.flogError
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.florisboard.libnative.KBoardLlmNative
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

enum class PredictionEngineMode {
    NGRAM_ONLY,
    LLM_HYBRID,
    RANDOMIZED_AB,
    SHADOW_AB,
}

enum class LlmModelChoice(
    val displayName: String,
    val assetPath: String?,
    val fileName: String,
) {
    SMOLLM2_135M(
        displayName = "SmolLM2-135M (97 MB · bundled)",
        assetPath = "models/smollm2-135m-q4_k_m.gguf",
        fileName = "smollm2-135m-q4_k_m.gguf",
    ),
    CUSTOM(
        displayName = "Custom (.gguf file)",
        assetPath = null,
        fileName = "custom.gguf",
    ),
}

sealed interface LlmStatus {
    data object Unloaded : LlmStatus
    data class Preparing(val message: String) : LlmStatus
    data class Ready(val modelLabel: String, val loadMs: Float) : LlmStatus
    data class Error(val message: String) : LlmStatus
}

/**
 * Manages the on-device `llama.cpp` GGUF engine on a dedicated single-threaded executor.
 *
 * Design for real-time keyboard latency:
 * - Pre-evaluates incremental KV-cache context asynchronously right after word commits / space
 *   (and while the user's thumb is mid-swipe) so `scoreCandidatesSync()` is a ~0.05 ms lookup
 *   against already-computed `log_probs`.
 * - Trims trailing whitespace from BPE prompts so the model predicts space-prefixed whole words.
 * - Optionally primes the KV-cache prefix with a short casual register + top personal words from
 *   [PersonalLanguageModel] (evaluated once and reused via KV prefix matching).
 */
class LlmPredictor(private val context: Context) {
    companion object {
        private const val CONTEXT_CHAR_WINDOW = 220
        private const val MIN_LOG_PROB = -10.0f
        private const val LOG_PROB_SPAN = 10.0f
    }

    private val prefs by FlorisPreferenceStore
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "KBoard-LLM").apply {
            priority = Thread.NORM_PRIORITY
            isDaemon = true
        }
    }
    private val llmDispatcher = executor.asCoroutineDispatcher()
    private val scope = CoroutineScope(llmDispatcher + SupervisorJob())

    private val _statusFlow = MutableStateFlow<LlmStatus>(LlmStatus.Unloaded)
    val statusFlow: StateFlow<LlmStatus> = _statusFlow.asStateFlow()

    // Owned exclusively by llmDispatcher (except handle/cachedContext read for fast sync check)
    @Volatile
    private var nativeHandle: Long = 0L
    @Volatile
    private var loadedModelKey: String? = null
    @Volatile
    private var lastEvaluatedKey: String? = null
    @Volatile
    private var cachedTopNextWordsKey: String? = null
    @Volatile
    private var cachedTopNextWords: List<Pair<String, Float>> = emptyList()
    @Volatile
    private var loadedModelLabel: String = "none"
    @Volatile
    private var loadedModelLoadMs: Float = 0f

    private val stylePrefixRef = AtomicReference<String>("")
    private val evalLock = Any()

    init {
        PerfLogger.init(context)
        // Reclaim storage from deprecated bundled GGUF models if extracted earlier
        scope.launch {
            val modelsDir = File(context.filesDir, "models")
            listOf("smollm2-360m-q4_k_m.gguf", "qwen2.5-0.5b-q4_k_m.gguf").forEach { obsolete ->
                File(modelsDir, obsolete).takeIf { it.exists() }?.delete()
            }
        }
    }

    val isReady: Boolean
        get() = nativeHandle != 0L && _statusFlow.value is LlmStatus.Ready

    val currentModelLabel: String
        get() = loadedModelLabel

    fun updateStylePrefix(topPersonalWords: List<String>) {
        if (!prefs.llm.personalStylePriming.get()) {
            stylePrefixRef.set("")
            return
        }
        val words = topPersonalWords.take(16).joinToString(", ")
        val prefix = if (words.isNotEmpty()) {
            "Casual text messages (common words: $words):\nHey, just checking in.\n"
        } else {
            "Casual text messages:\nHey, just checking in.\n"
        }
        stylePrefixRef.set(prefix)
    }

    /**
     * Synchronizes loaded model state with current preferences (loads chosen model or unloads if
     * `NGRAM_ONLY` is selected). Safe to call repeatedly.
     */
    fun syncWithPreferences(personalPrimerWords: List<String> = emptyList()) {
        updateStylePrefix(personalPrimerWords)
        scope.launch {
            val mode = prefs.llm.engineMode.get()
            val threads = prefs.llm.threadCount.get().coerceIn(1, 6)
            if (mode == PredictionEngineMode.NGRAM_ONLY) {
                unloadInternal()
                PerfLogger.updateRuntimeMeta(mode.name, "none", threads)
                return@launch
            }
            if (!KBoardLlmNative.isAvailable()) {
                _statusFlow.value = LlmStatus.Error("Native llama.cpp library unavailable on this ABI")
                PerfLogger.updateRuntimeMeta(mode.name, "unavailable", threads)
                return@launch
            }
            val choice = prefs.llm.modelChoice.get()
            val targetPath = resolveModelFile(choice) ?: return@launch
            val label = if (choice == LlmModelChoice.CUSTOM) {
                prefs.llm.customModelName.get().ifBlank { File(targetPath).name }
            } else {
                choice.displayName
            }
            PerfLogger.updateRuntimeMeta(mode.name, label, threads)
            val modelKey = "${choice.name}|$targetPath|$threads"
            if (loadedModelKey == modelKey && nativeHandle != 0L) {
                return@launch
            }
            loadInternal(
                path = targetPath,
                label = label,
                modelKey = modelKey,
                threads = threads,
            )
        }
    }

    /**
     * Imports a user-selected `.gguf` file from a Storage Access Framework URI into
     * `filesDir/models/custom.gguf` and switches the active model to [LlmModelChoice.CUSTOM].
     */
    suspend fun importCustomModel(uri: Uri, displayName: String): Result<File> = withContext(llmDispatcher) {
        runCatching {
            _statusFlow.value = LlmStatus.Preparing("Importing $displayName…")
            val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
            val dest = File(modelsDir, LlmModelChoice.CUSTOM.fileName)
            val tmp = File(modelsDir, "custom.gguf.tmp")
            val input = context.contentResolver.openInputStream(uri)
                ?: error("Could not open selected file")
            input.use { ins ->
                FileOutputStream(tmp).use { outs ->
                    ins.copyTo(outs, bufferSize = 256 * 1024)
                }
            }
            if (dest.exists()) dest.delete()
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
            prefs.llm.customModelPath.set(dest.absolutePath)
            prefs.llm.customModelName.set(displayName)
            prefs.llm.modelChoice.set(LlmModelChoice.CUSTOM)
            // Force reload if LLM is enabled
            loadedModelKey = null
            if (prefs.llm.engineMode.get() != PredictionEngineMode.NGRAM_ONLY) {
                val threads = prefs.llm.threadCount.get().coerceIn(1, 6)
                loadInternal(
                    path = dest.absolutePath,
                    label = displayName,
                    modelKey = "${LlmModelChoice.CUSTOM.name}|${dest.absolutePath}|$threads",
                    threads = threads,
                )
            } else {
                _statusFlow.value = LlmStatus.Unloaded
            }
            dest
        }.onFailure { e ->
            flogError { "Custom model import failed: $e" }
            _statusFlow.value = LlmStatus.Error("Import failed: ${e.message ?: "unknown error"}")
        }
    }

    /**
     * Asynchronously pre-evaluates the current text context in the background so logits are warm
     * before the user lifts their thumb from a glide swipe or pauses after Space.
     */
    fun precomputeContextAsync(textBefore: String) {
        if (nativeHandle == 0L) return
        val normalizedCtx = normalizeContextForPrompt(textBefore)
        if (normalizedCtx == lastEvaluatedKey) return
        scope.launch {
            evalContextInternal(normalizedCtx)
        }
    }

    /**
     * Evaluates (or hits cache for) [textBefore] and returns top LLM next-word candidates `(word, logProb)`.
     */
    suspend fun predictNextWords(textBefore: String, maxCount: Int): List<Pair<String, Float>> {
        if (nativeHandle == 0L) return emptyList()
        val normalizedCtx = normalizeContextForPrompt(textBefore)
        return withContext(llmDispatcher) {
            evalContextInternal(normalizedCtx)
            if (cachedTopNextWordsKey != normalizedCtx) {
                val handle = nativeHandle
                if (handle != 0L) {
                    val rawTop = synchronized(evalLock) {
                        if (nativeHandle != handle) emptyArray() else KBoardLlmNative.getTopNextWords(handle, 24)
                    }
                    cachedTopNextWords = rawTop.mapNotNull { entry ->
                        val tab = entry.indexOf('\t')
                        if (tab <= 0) null else {
                            val w = entry.substring(0, tab)
                            val lp = entry.substring(tab + 1).toFloatOrNull() ?: -15f
                            w to lp
                        }
                    }
                    cachedTopNextWordsKey = normalizedCtx
                }
            }
            cachedTopNextWords.take(maxCount)
        }
    }

    /**
     * Fast-path scoring of glide candidates against the latest pre-evaluated logits.
     *
     * Returns an array of additive log-likelihood boosts (`>= 0f`) parallel to [candidates], or
     * `null` if the model isn't ready or logits aren't warm for [textBefore].
     */
    fun scoreCandidatesIfWarm(textBefore: String, candidates: Array<String>): FloatArray? {
        val handle = nativeHandle
        if (handle == 0L || candidates.isEmpty()) return null
        val normalizedCtx = normalizeContextForPrompt(textBefore)
        if (normalizedCtx != lastEvaluatedKey) {
            InferenceDiagnostics.recordLlmWarmLookup(hit = false)
            return null
        }
        val t0Ns = System.nanoTime()
        val rawLogProbs = synchronized(evalLock) {
            if (nativeHandle != handle || normalizedCtx != lastEvaluatedKey) {
                InferenceDiagnostics.recordLlmWarmLookup(hit = false)
                return null
            }
            KBoardLlmNative.scoreWords(handle, candidates)
        }
        val scoreUs = (System.nanoTime() - t0Ns) / 1_000f
        InferenceDiagnostics.recordLlmWarmLookup(hit = true, scoreWordsUs = scoreUs)
        return normalizeLogProbsToBoosts(rawLogProbs)
    }

    /**
     * Evaluates [textBefore] if needed and scores [candidates] (used on background threads such as
     * Shadow A/B comparison or when logits weren't pre-warmed yet).
     */
    suspend fun scoreCandidatesAsync(textBefore: String, candidates: Array<String>): Pair<FloatArray, Float>? {
        if (nativeHandle == 0L || candidates.isEmpty()) return null
        val normalizedCtx = normalizeContextForPrompt(textBefore)
        return withContext(llmDispatcher) {
            val evalMs = evalContextInternal(normalizedCtx)
            val handle = nativeHandle
            if (handle == 0L || evalMs < 0f) return@withContext null
            val raw = synchronized(evalLock) {
                KBoardLlmNative.scoreWords(handle, candidates)
            }
            normalizeLogProbsToBoosts(raw) to evalMs
        }
    }

    fun shutdown() {
        scope.launch {
            unloadInternal()
        }
    }

    private fun normalizeLogProbsToBoosts(rawLogProbs: FloatArray): FloatArray {
        val out = FloatArray(rawLogProbs.size)
        for (i in rawLogProbs.indices) {
            val lp = rawLogProbs[i]
            if (!lp.isNaN() && lp > MIN_LOG_PROB) {
                // Map [-10..0] log-prob linearly onto [0..10] additive boost units (scaled by llmWeight)
                out[i] = (lp - MIN_LOG_PROB).coerceIn(0f, LOG_PROB_SPAN)
            }
        }
        return out
    }

    private fun normalizeContextForPrompt(textBefore: String): String {
        val trimmed = textBefore.trimEnd()
        val tail = if (trimmed.length > CONTEXT_CHAR_WINDOW) {
            val rawTail = trimmed.substring(trimmed.length - CONTEXT_CHAR_WINDOW)
            val firstSpace = rawTail.indexOf(' ')
            if (firstSpace in 1 until 24) rawTail.substring(firstSpace + 1) else rawTail
        } else {
            trimmed
        }
        return tail
    }

    private fun buildFullPrompt(normalizedContext: String): String {
        val prefix = if (prefs.llm.personalStylePriming.get()) stylePrefixRef.get() else ""
        return when {
            normalizedContext.isEmpty() && prefix.isNotEmpty() -> prefix.trimEnd()
            normalizedContext.isEmpty() -> "Hey."
            prefix.isNotEmpty() -> "$prefix$normalizedContext"
            else -> normalizedContext
        }
    }

    private fun evalContextInternal(normalizedContext: String): Float {
        val handle = nativeHandle
        if (handle == 0L) return -1f
        if (normalizedContext == lastEvaluatedKey) return 0f

        val fullPrompt = buildFullPrompt(normalizedContext)
        val cpuBefore = try { Process.getElapsedCpuTime() } catch (_: Throwable) { 0L }
        var evalStats = intArrayOf(0, 0, 0)
        val ms = synchronized(evalLock) {
            if (nativeHandle != handle) return -1f
            val evalMs = KBoardLlmNative.evalContext(handle, fullPrompt)
            if (evalMs >= 0f) {
                evalStats = KBoardLlmNative.getLastEvalStats(handle)
                lastEvaluatedKey = normalizedContext
                cachedTopNextWordsKey = null
            }
            evalMs
        }
        val cpuAfter = try { Process.getElapsedCpuTime() } catch (_: Throwable) { cpuBefore }
        if (ms > 0f) {
            InferenceDiagnostics.recordLlmEvalLatency(
                ms = ms,
                totalTokens = evalStats.getOrElse(0) { 0 },
                reusedTokens = evalStats.getOrElse(1) { 0 },
                evaluatedTokens = evalStats.getOrElse(2) { 0 },
                cpuDeltaMs = (cpuAfter - cpuBefore).coerceAtLeast(0L).toFloat(),
            )
        }
        return ms
    }

    /**
     * Runs a deterministic on-device benchmark across realistic conversational sentences on the
     * currently selected GGUF model, measuring cold prefill, incremental eval avg/p95, KV-cache
     * prefix reuse, JNI `scoreWords` latency, CPU ms/word, and post-run PSS/RSS memory.
     */
    suspend fun runOnDeviceBenchmark(onProgress: (String) -> Unit): Result<BenchmarkSummary> =
        withContext(llmDispatcher) {
            runCatching {
                if (!KBoardLlmNative.isAvailable()) {
                    error("Native llama.cpp library unavailable")
                }
                val choice = prefs.llm.modelChoice.get()
                val threads = prefs.llm.threadCount.get().coerceIn(1, 6)
                val targetPath = resolveModelFile(choice) ?: error("Selected model file unavailable")
                val label = if (choice == LlmModelChoice.CUSTOM) {
                    prefs.llm.customModelName.get().ifBlank { File(targetPath).name }
                } else {
                    choice.displayName
                }
                val modelKey = "${choice.name}|$targetPath|$threads"
                val wasUnloaded = (nativeHandle == 0L)

                if (loadedModelKey != modelKey || nativeHandle == 0L) {
                    onProgress("Loading $label…")
                    loadInternal(path = targetPath, label = label, modelKey = modelKey, threads = threads)
                }
                val handle = nativeHandle
                if (handle == 0L) error("Failed to load $label")

                val sentences = listOf(
                    "I think we should probably leave around five today so we beat traffic",
                    "Are you going to be free for dinner tomorrow night near downtown",
                    "Just wanted to let you know that I am on my way home now",
                    "Can you send me the link to that article you were talking about",
                    "I totally forgot to grab coffee before the morning meeting started",
                    "Let me know when you get a chance to look over the draft",
                    "We had a great time hiking up by the lake last weekend",
                    "Sorry I missed your call earlier I was stuck in the car",
                )
                val probeCandidates = arrayOf(
                    "the", "to", "and", "of", "in", "that", "is", "for", "you", "it",
                    "on", "with", "be", "at", "have", "from", "form", "well", "we'll",
                    "way", "home", "now", "about", "there",
                )

                val prefillTimes = ArrayList<Float>()
                val incTimes = ArrayList<Float>()
                val scoreTimesUs = ArrayList<Float>()
                var totalToks = 0L
                var reusedToks = 0L
                var wordSteps = 0

                val cpuStart = try { Process.getElapsedCpuTime() } catch (_: Throwable) { 0L }

                for ((sIdx, sentence) in sentences.withIndex()) {
                    onProgress("Benchmarking $label (${sIdx + 1}/${sentences.size})…")
                    val words = sentence.split(' ')
                    val sb = StringBuilder()
                    for (wIdx in 0 until words.lastIndex) {
                        if (sb.isNotEmpty()) sb.append(' ')
                        sb.append(words[wIdx])
                        val prompt = sb.toString()
                        val evalMs: Float
                        val stats: IntArray
                        val scoreUs: Float
                        synchronized(evalLock) {
                            if (nativeHandle != handle) error("Model unloaded during benchmark")
                            evalMs = KBoardLlmNative.evalContext(handle, prompt)
                            stats = KBoardLlmNative.getLastEvalStats(handle)
                            val tScore = System.nanoTime()
                            KBoardLlmNative.scoreWords(handle, probeCandidates)
                            scoreUs = (System.nanoTime() - tScore) / 1_000f
                        }
                        if (evalMs >= 0f) {
                            if (wIdx == 0) {
                                prefillTimes.add(evalMs)
                            } else {
                                incTimes.add(evalMs)
                                wordSteps++
                            }
                            totalToks += stats.getOrElse(0) { 0 }.toLong()
                            reusedToks += stats.getOrElse(1) { 0 }.toLong()
                            scoreTimesUs.add(scoreUs)
                        }
                    }
                }

                val cpuEnd = try { Process.getElapsedCpuTime() } catch (_: Throwable) { cpuStart }
                val totalEvalSteps = (prefillTimes.size + wordSteps).coerceAtLeast(1)
                val mem = PerfLogger.sampleMemory()
                val sortedInc = incTimes.sorted()
                val p95Inc = if (sortedInc.isEmpty()) 0f else sortedInc[((sortedInc.size - 1) * 0.95f).toInt()]

                val summary = BenchmarkSummary(
                    timestampMs = System.currentTimeMillis(),
                    modelLabel = loadedModelLabel,
                    threads = threads,
                    loadMs = loadedModelLoadMs,
                    coldPrefillAvgMs = if (prefillTimes.isEmpty()) 0f else prefillTimes.sum() / prefillTimes.size,
                    incEvalAvgMs = if (incTimes.isEmpty()) 0f else incTimes.sum() / incTimes.size,
                    incEvalP95Ms = p95Inc,
                    scoreWordsAvgUs = if (scoreTimesUs.isEmpty()) 0f else scoreTimesUs.sum() / scoreTimesUs.size,
                    kvReusePct = if (totalToks <= 0L) 0f else 100f * reusedToks / totalToks.toFloat(),
                    cpuMsPerWord = (cpuEnd - cpuStart).coerceAtLeast(0L).toFloat() / totalEvalSteps,
                    memory = mem,
                )
                InferenceDiagnostics.recordBenchmarkResult(summary)

                // Restore unloaded state if user is currently in NGRAM_ONLY mode
                if (wasUnloaded && prefs.llm.engineMode.get() == PredictionEngineMode.NGRAM_ONLY) {
                    unloadInternal()
                }
                summary
            }
        }

    private fun resolveModelFile(choice: LlmModelChoice): String? {
        if (choice == LlmModelChoice.CUSTOM) {
            val customPath = prefs.llm.customModelPath.get()
            if (customPath.isBlank() || !File(customPath).exists()) {
                _statusFlow.value = LlmStatus.Error("No custom .gguf model imported yet")
                return null
            }
            return customPath
        }
        val assetPath = choice.assetPath ?: return null
        val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
        val target = File(modelsDir, choice.fileName)
        val expectedSize = try {
            context.assets.openFd(assetPath).use { it.length }
        } catch (_: Throwable) {
            -1L
        }
        if (target.exists() && (expectedSize <= 0L || target.length() == expectedSize)) {
            return target.absolutePath
        }
        _statusFlow.value = LlmStatus.Preparing("Extracting ${choice.displayName}…")
        return try {
            val tmp = File(modelsDir, "${choice.fileName}.tmp")
            context.assets.open(assetPath).use { ins ->
                FileOutputStream(tmp).use { outs ->
                    ins.copyTo(outs, bufferSize = 256 * 1024)
                }
            }
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            target.absolutePath
        } catch (e: Exception) {
            flogError { "Failed to extract bundled model $assetPath: $e" }
            _statusFlow.value = LlmStatus.Error("Bundled model missing: ${choice.fileName}")
            null
        }
    }

    private fun loadInternal(path: String, label: String, modelKey: String, threads: Int) {
        unloadInternal()
        _statusFlow.value = LlmStatus.Preparing("Loading $label…")
        val t0 = System.nanoTime()
        val handle = KBoardLlmNative.loadModel(path, nCtx = 384, nThreads = threads)
        val loadMs = (System.nanoTime() - t0) / 1_000_000f
        if (handle == 0L) {
            _statusFlow.value = LlmStatus.Error("Failed to load $label")
            return
        }
        synchronized(evalLock) {
            nativeHandle = handle
            loadedModelKey = modelKey
            loadedModelLabel = label
            loadedModelLoadMs = loadMs
            lastEvaluatedKey = null
            cachedTopNextWordsKey = null
            cachedTopNextWords = emptyList()
        }
        _statusFlow.value = LlmStatus.Ready(modelLabel = label, loadMs = loadMs)
        // Warm up the KV-cache style prefix immediately
        evalContextInternal("")
        val mem = InferenceDiagnostics.recordMemorySample("model_loaded")
        PerfLogger.logEvent(
            event = "model_load",
            model = label,
            threads = threads,
            fields = mapOf(
                "load_ms" to loadMs,
                "pss_mb" to mem.pssMb,
                "vm_rss_mb" to mem.vmRssMb,
                "rss_anon_mb" to mem.rssAnonMb,
                "rss_file_mb" to mem.rssFileMb,
            ),
        )
    }

    private fun unloadInternal() {
        val old = synchronized(evalLock) {
            val h = nativeHandle
            nativeHandle = 0L
            loadedModelKey = null
            loadedModelLabel = "none"
            loadedModelLoadMs = 0f
            lastEvaluatedKey = null
            cachedTopNextWordsKey = null
            cachedTopNextWords = emptyList()
            h
        }
        if (old != 0L) {
            KBoardLlmNative.unloadModel(old)
            InferenceDiagnostics.recordMemorySample("model_unloaded")
        }
        _statusFlow.value = LlmStatus.Unloaded
    }
}
