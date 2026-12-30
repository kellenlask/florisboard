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

import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.Process
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Snapshot of KBoard process memory, CPU time, and device thermal status.
 */
data class MemorySnapshot(
    val timestampMs: Long = System.currentTimeMillis(),
    val pssKb: Long = 0L,
    val vmRssKb: Long = 0L,
    val rssAnonKb: Long = 0L,
    val rssFileKb: Long = 0L,
    val nativeHeapKb: Long = 0L,
    val jvmHeapKb: Long = 0L,
    val cpuTimeMs: Long = 0L,
    val thermalStatus: Int = 0,
) {
    val pssMb: Float get() = pssKb / 1024f
    val vmRssMb: Float get() = vmRssKb / 1024f
    val rssAnonMb: Float get() = rssAnonKb / 1024f
    val rssFileMb: Float get() = rssFileKb / 1024f
    val nativeHeapMb: Float get() = nativeHeapKb / 1024f
    val jvmHeapMb: Float get() = jvmHeapKb / 1024f

    val thermalLabel: String
        get() = when (thermalStatus) {
            0 -> "Nominal"
            1 -> "Light"
            2 -> "Moderate"
            3 -> "Severe"
            4 -> "Critical"
            5 -> "Emergency"
            6 -> "Shutdown"
            else -> "Status($thermalStatus)"
        }
}

/**
 * Structured performance & telemetry logger.
 *
 * Writes compact one-line JSON events to:
 * 1. Android `logcat` under tag `KBoardPerf` (`adb logcat -s KBoardPerf:I`)
 * 2. Rotating on-device JSONL file `filesDir/logs/perf.jsonl` (max 5 MB, rotated to `perf.jsonl.1`)
 *    which can be exported from Inference Lab or pulled via:
 *    `adb exec-out run-as com.kellenlask.kboard.debug cat files/logs/perf.jsonl > perf.jsonl`
 */
object PerfLogger {
    const val LOG_TAG = "KBoardPerf"
    private const val MAX_LOG_BYTES = 5L * 1024L * 1024L

    @Volatile
    var enabled: Boolean = true

    @Volatile
    var includeText: Boolean = false

    @Volatile
    var activeEngineMode: String = "NGRAM_ONLY"

    @Volatile
    var activeModelLabel: String = "none"

    @Volatile
    var activeThreads: Int = 4

    @Volatile
    private var logFile: File? = null

    @Volatile
    private var rotatedLogFile: File? = null

    @Volatile
    private var powerManager: PowerManager? = null

    private val writerExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "KBoard-PerfLog").apply {
            priority = Thread.MIN_PRIORITY
            isDaemon = true
        }
    }

    fun init(context: Context) {
        val appCtx = context.applicationContext ?: context
        if (logFile == null) {
            val dir = File(appCtx.filesDir, "logs").apply { mkdirs() }
            logFile = File(dir, "perf.jsonl")
            rotatedLogFile = File(dir, "perf.jsonl.1")
        }
        if (powerManager == null) {
            powerManager = try {
                appCtx.getSystemService(Context.POWER_SERVICE) as? PowerManager
            } catch (_: Throwable) {
                null
            }
        }
    }

    fun updateRuntimeMeta(engineMode: String, modelLabel: String, threads: Int) {
        activeEngineMode = engineMode
        activeModelLabel = modelLabel
        activeThreads = threads
    }

    fun sampleMemory(): MemorySnapshot {
        var vmRssKb = 0L
        var rssAnonKb = 0L
        var rssFileKb = 0L
        try {
            File("/proc/self/status").forEachLine { line ->
                when {
                    line.startsWith("VmRSS:") -> vmRssKb = parseProcKb(line)
                    line.startsWith("RssAnon:") -> rssAnonKb = parseProcKb(line)
                    line.startsWith("RssFile:") -> rssFileKb = parseProcKb(line)
                }
            }
        } catch (_: Throwable) {
            // Non-Linux or unit-test host
        }

        val pssKb = try {
            val mi = Debug.MemoryInfo()
            Debug.getMemoryInfo(mi)
            mi.totalPss.toLong()
        } catch (_: Throwable) {
            vmRssKb
        }

        val nativeHeapKb = try {
            Debug.getNativeHeapAllocatedSize() / 1024L
        } catch (_: Throwable) {
            0L
        }

        val rt = Runtime.getRuntime()
        val jvmHeapKb = (rt.totalMemory() - rt.freeMemory()) / 1024L

        val cpuTimeMs = try {
            Process.getElapsedCpuTime()
        } catch (_: Throwable) {
            0L
        }

        val thermal = try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                powerManager?.currentThermalStatus ?: 0
            } else {
                0
            }
        } catch (_: Throwable) {
            0
        }

        return MemorySnapshot(
            timestampMs = System.currentTimeMillis(),
            pssKb = pssKb,
            vmRssKb = vmRssKb,
            rssAnonKb = rssAnonKb,
            rssFileKb = rssFileKb,
            nativeHeapKb = nativeHeapKb,
            jvmHeapKb = jvmHeapKb,
            cpuTimeMs = cpuTimeMs,
            thermalStatus = thermal,
        )
    }

    fun logEvent(
        event: String,
        fields: Map<String, Any?> = emptyMap(),
        engineMode: String = activeEngineMode,
        model: String = activeModelLabel,
        threads: Int = activeThreads,
    ) {
        if (!enabled) return
        val json = buildJsonLine(
            event = event,
            engineMode = engineMode,
            model = model,
            threads = threads,
            fields = fields,
        )
        try {
            Log.i(LOG_TAG, json)
        } catch (_: Throwable) {
            // Unit test JVM without Android Log mock
        }
        val target = logFile ?: return
        val rotated = rotatedLogFile
        writerExecutor.execute {
            try {
                if (target.exists() && target.length() >= MAX_LOG_BYTES && rotated != null) {
                    if (rotated.exists()) rotated.delete()
                    target.renameTo(rotated)
                }
                FileOutputStream(target, true).use { fos ->
                    fos.write(json.toByteArray(Charsets.UTF_8))
                    fos.write('\n'.code)
                }
            } catch (_: Throwable) {
                // Never disrupt IME typing on disk error
            }
        }
    }

    fun runAsync(block: () -> Unit) {
        writerExecutor.execute {
            try {
                block()
            } catch (_: Throwable) {
            }
        }
    }

    fun getLogSizeBytes(): Long {
        val a = logFile?.takeIf { it.exists() }?.length() ?: 0L
        val b = rotatedLogFile?.takeIf { it.exists() }?.length() ?: 0L
        return a + b
    }

    fun clearLogs() {
        val target = logFile
        val rotated = rotatedLogFile
        writerExecutor.execute {
            try {
                if (target?.exists() == true) target.delete()
                if (rotated?.exists() == true) rotated.delete()
            } catch (_: Throwable) {
            }
        }
    }

    fun exportToUri(context: Context, uri: Uri): Result<Long> = runCatching {
        val out = context.contentResolver.openOutputStream(uri)
            ?: error("Could not open export destination")
        var totalBytes = 0L
        out.use { os ->
            val files = listOfNotNull(rotatedLogFile, logFile).filter { it.exists() }
            for (f in files) {
                FileInputStream(f).use { ins ->
                    totalBytes += ins.copyTo(os, bufferSize = 64 * 1024)
                }
            }
        }
        totalBytes
    }

    fun formatSummaryReport(stats: SessionStatsSnapshot): String {
        val mem = stats.latestMemory
        val base = stats.baselineMemory
        return buildString {
            appendLine("# KBoard Performance Report")
            appendLine("Mode: $activeEngineMode | Model: $activeModelLabel | Threads: $activeThreads")
            appendLine()
            appendLine("## Memory & System")
            if (mem != null) {
                appendLine(
                    String.format(
                        Locale.US,
                        "- PSS: %.1f MB | VmRSS: %.1f MB (Anon/Dirty: %.1f MB, File/mmap: %.1f MB)",
                        mem.pssMb, mem.vmRssMb, mem.rssAnonMb, mem.rssFileMb,
                    )
                )
                appendLine(
                    String.format(
                        Locale.US,
                        "- Native Heap: %.1f MB | JVM Heap: %.1f MB | Thermal: %s",
                        mem.nativeHeapMb, mem.jvmHeapMb, mem.thermalLabel,
                    )
                )
                if (base != null) {
                    appendLine(
                        String.format(
                            Locale.US,
                            "- Delta vs N-gram baseline: PSS %+.1f MB | Anon %+.1f MB | File %+.1f MB",
                            mem.pssMb - base.pssMb,
                            mem.rssAnonMb - base.rssAnonMb,
                            mem.rssFileMb - base.rssFileMb,
                        )
                    )
                }
            } else {
                appendLine("- No memory sample recorded yet")
            }
            appendLine("- onTrimMemory events: ${stats.trimMemoryCount} (last=${stats.lastTrimLevel ?: "none"})")
            appendLine()
            appendLine("## Typing & Glide")
            appendLine("- Commits: ${stats.totalGlideCommits} | Undo: ${stats.totalGlideBackspaces} | Smartbar alt: ${stats.totalSmartbarReplacements} | Retention: ${stats.glideRetentionRatePct?.let { "%.1f%%".format(Locale.US, it) } ?: "—"}")
            appendLine("- Glide latency avg/p95: ${"%.2f".format(Locale.US, stats.avgGlideMs)} ms / ${"%.2f".format(Locale.US, stats.p95GlideMs)} ms")
            appendLine("- Tap latency avg/p95: ${"%.2f".format(Locale.US, stats.avgTapMs)} ms / ${"%.2f".format(Locale.US, stats.p95TapMs)} ms")
            appendLine()
            appendLine("## LLM Pipeline & Shadow A/B")
            appendLine("- Warm logit hit rate: ${stats.llmWarmHitRatePct?.let { "%.1f%% (%d/%d)".format(Locale.US, it, stats.llmWarmHits, stats.llmWarmHits + stats.llmWarmMisses) } ?: "—"}")
            appendLine("- KV-cache prefix reuse: ${stats.kvCacheReusePct?.let { "%.1f%% (%d/%d tok)".format(Locale.US, it, stats.llmReusedTokens, stats.llmTotalTokens) } ?: "—"}")
            appendLine("- Cold prefill avg: ${"%.1f".format(Locale.US, stats.avgPrefillMs)} ms | Incremental eval avg/p95: ${"%.1f".format(Locale.US, stats.avgIncEvalMs)} / ${"%.1f".format(Locale.US, stats.p95IncEvalMs)} ms")
            appendLine("- JNI scoreWords avg: ${"%.0f".format(Locale.US, stats.avgScoreWordsUs)} us | Avg CPU/eval: ${"%.1f".format(Locale.US, stats.avgEvalCpuMs)} ms")
            appendLine("- Shadow A/B agreement: ${stats.shadowAgreementPct?.let { "%.1f%% (%d/%d)".format(Locale.US, it, stats.shadowAgreed, stats.shadowTotal) } ?: "—"}")
            appendLine("- Disagreement outcomes: LLM wins=${stats.shadowLlmWins}, N-gram kept=${stats.shadowNgramKept}, Both wrong=${stats.shadowBothWrong}")
            if (stats.abScorecards.isNotEmpty()) {
                appendLine()
                appendLine("## Blind Randomized A/B (50/50) Scorecards")
                for (c in stats.abScorecards) {
                    val ngRet = c.ngramArm.retentionPct?.let { "%.1f%%".format(Locale.US, it) } ?: "—"
                    val llmRet = c.llmArm.retentionPct?.let { "%.1f%%".format(Locale.US, it) } ?: "—"
                    val ngDis = c.ngramArm.disagreedRetentionPct?.let { "%.1f%%".format(Locale.US, it) } ?: "—"
                    val llmDis = c.llmArm.disagreedRetentionPct?.let { "%.1f%%".format(Locale.US, it) } ?: "—"
                    val lift = c.disagreedLiftPct?.let { "%+.1f%%".format(Locale.US, it) } ?: "—"
                    val ngNw = c.ngramArm.nextWordAcceptPct?.let { "%.1f%%".format(Locale.US, it) } ?: "—"
                    val llmNw = c.llmArm.nextWordAcceptPct?.let { "%.1f%%".format(Locale.US, it) } ?: "—"
                    appendLine("- ${c.modelLabel}: Overall NG=$ngRet(n=${c.ngramArm.commits}) vs LLM=$llmRet(n=${c.llmArm.commits}) | Disagreed NG=$ngDis(n=${c.ngramArm.disagreedCommits}) vs LLM=$llmDis(n=${c.llmArm.disagreedCommits}) lift=$lift | NextWord NG=$ngNw vs LLM=$llmNw | cold=${c.coldFallbacks}")
                }
            }
            if (stats.benchmarkHistory.isNotEmpty()) {
                appendLine()
                appendLine("## On-Device Benchmarks")
                for (b in stats.benchmarkHistory) {
                    appendLine(
                        String.format(
                            Locale.US,
                            "- %s (%dt): load=%.0fms prefill=%.1fms inc=%.1f/%.1fms (p95) kv=%.0f%% score=%.0fus cpu=%.1fms/w PSS=%.0fMB (Anon=%.0fMB File=%.0fMB)",
                            b.modelLabel, b.threads, b.loadMs, b.coldPrefillAvgMs, b.incEvalAvgMs, b.incEvalP95Ms,
                            b.kvReusePct, b.scoreWordsAvgUs, b.cpuMsPerWord, b.memory.pssMb, b.memory.rssAnonMb, b.memory.rssFileMb,
                        )
                    )
                }
            }
        }
    }

    private fun parseProcKb(line: String): Long {
        val parts = line.trim().split(Regex("\\s+"))
        return if (parts.size >= 2) parts[1].toLongOrNull() ?: 0L else 0L
    }

    private fun buildJsonLine(
        event: String,
        engineMode: String,
        model: String,
        threads: Int,
        fields: Map<String, Any?>,
    ): String {
        val sb = StringBuilder(256)
        sb.append("{\"ts\":").append(System.currentTimeMillis())
        sb.append(",\"event\":\"").append(escapeJson(event)).append('"')
        sb.append(",\"mode\":\"").append(escapeJson(engineMode)).append('"')
        sb.append(",\"model\":\"").append(escapeJson(model)).append('"')
        sb.append(",\"threads\":").append(threads)
        for ((k, v) in fields) {
            if (v == null) continue
            sb.append(",\"").append(escapeJson(k)).append("\":")
            when (v) {
                is Number -> {
                    if (v is Float && (v.isNaN() || v.isInfinite())) {
                        sb.append("null")
                    } else if (v is Double && (v.isNaN() || v.isInfinite())) {
                        sb.append("null")
                    } else if (v is Float || v is Double) {
                        sb.append(String.format(Locale.US, "%.3f", v.toDouble()))
                    } else {
                        sb.append(v.toString())
                    }
                }
                is Boolean -> sb.append(if (v) "true" else "false")
                else -> sb.append('"').append(escapeJson(v.toString())).append('"')
            }
        }
        sb.append('}')
        return sb.toString()
    }

    private fun escapeJson(s: String): String {
        val sb = StringBuilder(s.length + 8)
        for (ch in s) {
            when (ch) {
                '\\' -> sb.append("\\\\")
                '"' -> sb.append("\\\"")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch.code < 0x20) {
                    sb.append(String.format(Locale.US, "\\u%04x", ch.code))
                } else {
                    sb.append(ch)
                }
            }
        }
        return sb.toString()
    }
}
