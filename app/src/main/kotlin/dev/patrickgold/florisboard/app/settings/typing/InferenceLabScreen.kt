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

package dev.patrickgold.florisboard.app.settings.typing

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.DeleteForever
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.RestartAlt
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.ListItemDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.app.components.FlorisScreenNg
import dev.patrickgold.florisboard.app.components.ScrollableScreenColumn
import dev.patrickgold.florisboard.app.components.SegmentedListColumn
import dev.patrickgold.florisboard.ime.nlp.GlideSwipeTrace
import dev.patrickgold.florisboard.ime.nlp.InferenceDiagnostics
import dev.patrickgold.florisboard.ime.nlp.PerfLogger
import dev.patrickgold.florisboard.ime.nlp.latin.LlmModelChoice
import dev.patrickgold.florisboard.ime.nlp.latin.LlmStatus
import dev.patrickgold.florisboard.ime.nlp.latin.PersonalLanguageModel
import dev.patrickgold.florisboard.ime.nlp.latin.PredictionEngineMode
import dev.patrickgold.florisboard.nlpManager
import dev.patrickgold.florisboard.subtypeManager
import dev.patrickgold.jetpref.datastore.model.collectAsState
import dev.patrickgold.jetpref.datastore.ui.DialogSliderPreference
import dev.patrickgold.jetpref.datastore.ui.ExperimentalJetPrefDatastoreUi
import dev.patrickgold.jetpref.datastore.ui.ListPreference
import dev.patrickgold.jetpref.datastore.ui.Preference
import dev.patrickgold.jetpref.datastore.ui.SwitchPreference
import dev.patrickgold.jetpref.datastore.ui.listPrefEntries
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalJetPrefDatastoreUi::class)
@Composable
fun InferenceLabScreen() {
    val prefs by FlorisPreferenceStore
    val context = LocalContext.current
    val nlpManager by context.nlpManager()
    val subtypeManager by context.subtypeManager()
    val scope = rememberCoroutineScope()

    val activeSubtype by subtypeManager.activeSubtypeFlow.collectAsState()
    val sessionStats by InferenceDiagnostics.statsFlow.collectAsState()
    val llmStatus by nlpManager.llmStatusFlow.collectAsState()
    val engineMode by prefs.llm.engineMode.collectAsState()
    val customModelName by prefs.llm.customModelName.collectAsState()
    var lmStats by remember { mutableStateOf<PersonalLanguageModel.StatsSnapshot?>(null) }
    var dictSize by remember { mutableIntStateOf(0) }
    var suppressedCount by remember { mutableIntStateOf(0) }
    var refreshTrigger by remember { mutableIntStateOf(0) }
    var confirmResetLm by remember { mutableStateOf(false) }
    var benchmarkRunning by remember { mutableStateOf(false) }
    var benchmarkProgress by remember { mutableStateOf<String?>(null) }
    var logSizeBytes by remember { mutableLongStateOf(PerfLogger.getLogSizeBytes()) }

    val customModelPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        val displayName = resolveDisplayName(context, uri)
        if (!displayName.endsWith(".gguf", ignoreCase = true)) {
            Toast.makeText(
                context,
                "Selected file ($displayName) doesn't end in .gguf — attempting import anyway",
                Toast.LENGTH_LONG,
            ).show()
        }
        scope.launch {
            val result = nlpManager.importCustomLlmModel(uri, displayName)
            result.onSuccess {
                Toast.makeText(context, "Imported $displayName", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, "Import failed: ${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    val perfLogExporter = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/x-ndjson"),
    ) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            val result = withContext(Dispatchers.IO) { PerfLogger.exportToUri(context, uri) }
            result.onSuccess { bytes ->
                Toast.makeText(context, "Exported ${bytes / 1024} KB of JSONL logs", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, "Export failed: ${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    LaunchedEffect(activeSubtype, refreshTrigger, sessionStats.totalGlideCommits, sessionStats.totalTapQueries) {
        lmStats = nlpManager.snapshotPersonalStats(activeSubtype, topLimit = 12)
        dictSize = nlpManager.getDictionarySize(activeSubtype)
        suppressedCount = nlpManager.getSuppressedWords().size
        logSizeBytes = PerfLogger.getLogSizeBytes()
        if (sessionStats.latestMemory == null) {
            withContext(Dispatchers.IO) { InferenceDiagnostics.recordMemorySample("lab_open") }
        }
    }

    if (confirmResetLm) {
        AlertDialog(
            onDismissRequest = { confirmResetLm = false },
            title = { Text("Reset personal language model?") },
            text = {
                Text(
                    "This clears all learned personal unigrams, bigrams, and trigrams for ${activeSubtype.primaryLocale.language.uppercase()}. " +
                        "Bundled dictionaries, user dictionary entries, and suppressed words are kept."
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        confirmResetLm = false
                        scope.launch {
                            nlpManager.resetPersonalModel(activeSubtype)
                            refreshTrigger++
                            Toast.makeText(context, "Personal language model reset", Toast.LENGTH_SHORT).show()
                        }
                    }
                ) {
                    Text("Reset")
                }
            },
            dismissButton = {
                TextButton(onClick = { confirmResetLm = false }) {
                    Text("Cancel")
                }
            },
        )
    }

    FlorisScreenNg(
        title = "Inference Lab & Live Stats",
        previewFieldVisible = true,
    ) { contentPadding ->
        ScrollableScreenColumn(contentPadding) {
            // 1. On-Device LLM Prediction Engine & A/B Feature Flag
            SegmentedListColumn(title = "On-Device LLM Engine (A/B Prototype)") {
                val count = 7
                val statusText = when (val s = llmStatus) {
                    is LlmStatus.Unloaded -> "Unloaded (0 MB RAM · N-gram baseline active)"
                    is LlmStatus.Preparing -> s.message
                    is LlmStatus.Ready -> "Ready · ${s.modelLabel} (loaded in ${"%.0f".format(s.loadMs)} ms)"
                    is LlmStatus.Error -> "Error: ${s.message}"
                }
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    icon = Icons.Default.Memory,
                    title = "Engine status",
                    summary = statusText,
                    onClick = { nlpManager.syncLlmWithPreferences() },
                )
                ListPreference(
                    prefs.llm.engineMode,
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    title = "Prediction engine mode",
                    entries = listPrefEntries {
                        entry(
                            key = PredictionEngineMode.NGRAM_ONLY,
                            label = "N-Gram Only (Baseline)",
                            description = "Fast personal + bundled bigrams/trigrams only",
                        )
                        entry(
                            key = PredictionEngineMode.LLM_HYBRID,
                            label = "LLM + Personal LM (Hybrid)",
                            description = "Re-rank top-24 glide candidates & next-word predictions with on-device LLM",
                        )
                        entry(
                            key = PredictionEngineMode.RANDOMIZED_AB,
                            label = "Blind Randomized A/B (50/50)",
                            description = "Flip a 50/50 coin on every swipe & next-word between N-gram and LLM to measure unbiased win-rate per model",
                        )
                        entry(
                            key = PredictionEngineMode.SHADOW_AB,
                            label = "Shadow A/B Compare",
                            description = "Commit N-gram baseline while running LLM silently in background to compare",
                        )
                    },
                )
                ListPreference(
                    prefs.llm.modelChoice,
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    title = "Active GGUF model",
                    entries = listPrefEntries {
                        entry(
                            key = LlmModelChoice.SMOLLM2_135M,
                            label = LlmModelChoice.SMOLLM2_135M.displayName,
                        )
                        entry(
                            key = LlmModelChoice.SMOLLM2_360M,
                            label = LlmModelChoice.SMOLLM2_360M.displayName,
                        )
                        entry(
                            key = LlmModelChoice.QWEN25_05B,
                            label = LlmModelChoice.QWEN25_05B.displayName,
                        )
                        entry(
                            key = LlmModelChoice.CUSTOM,
                            label = if (customModelName.isNotBlank()) {
                                "Custom ($customModelName)"
                            } else {
                                LlmModelChoice.CUSTOM.displayName
                            },
                        )
                    },
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(3, count),
                    icon = Icons.Default.FileOpen,
                    title = "Load custom .gguf model",
                    summary = if (customModelName.isNotBlank()) {
                        "Loaded: $customModelName · Tap to pick another .gguf file"
                    } else {
                        "Import any local llama.cpp-compatible base .gguf file from storage"
                    },
                    onClick = { customModelPicker.launch(arrayOf("*/*")) },
                )
                DialogSliderPreference(
                    prefs.llm.glideWeightPercent,
                    shapes = ListItemDefaults.segmentedShapes(4, count),
                    title = "LLM glide re-rank weight",
                    valueLabel = { "${"%.2f".format(it / 100f)} (default 0.45)" },
                    min = 0,
                    max = 150,
                    stepIncrement = 5,
                )
                SwitchPreference(
                    prefs.llm.personalStylePriming,
                    shapes = ListItemDefaults.segmentedShapes(5, count),
                    title = "Personal style KV-prefix priming",
                    summary = "Prime the LLM's cached prefix with your top personal vocabulary words",
                )
                DialogSliderPreference(
                    prefs.llm.threadCount,
                    shapes = ListItemDefaults.segmentedShapes(6, count),
                    title = "LLM CPU threads",
                    valueLabel = { "$it threads (default 4)" },
                    min = 1,
                    max = 6,
                    stepIncrement = 1,
                )
            }

            // 2. Memory & System Health Card
            StatsCard(title = "Memory & System Health (Live)") {
                val mem = sessionStats.latestMemory
                val base = sessionStats.baselineMemory
                if (mem != null) {
                    StatRow("Process PSS / VmRSS", "${"%.1f".format(mem.pssMb)} MB / ${"%.1f".format(mem.vmRssMb)} MB")
                    StatRow(
                        "RSS split (Dirty Anon / mmap File)",
                        "${"%.1f".format(mem.rssAnonMb)} MB / ${"%.1f".format(mem.rssFileMb)} MB",
                    )
                    StatRow(
                        "Native Heap / JVM Heap",
                        "${"%.1f".format(mem.nativeHeapMb)} MB / ${"%.1f".format(mem.jvmHeapMb)} MB",
                    )
                    if (base != null) {
                        StatRow(
                            "Delta vs N-gram baseline",
                            "PSS ${"%+.1f".format(mem.pssMb - base.pssMb)} MB · Anon ${"%+.1f".format(mem.rssAnonMb - base.rssAnonMb)} MB",
                        )
                    }
                    StatRow(
                        "Thermal / onTrimMemory",
                        "${mem.thermalLabel} · ${sessionStats.trimMemoryCount} trim events",
                    )
                } else {
                    Text(
                        text = "Sampling process memory…",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Spacer(Modifier.height(6.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End,
                ) {
                    OutlinedButton(
                        onClick = {
                            scope.launch {
                                withContext(Dispatchers.IO) { InferenceDiagnostics.recordMemorySample("manual") }
                                logSizeBytes = PerfLogger.getLogSizeBytes()
                            }
                        },
                    ) {
                        Text("Sample memory now", fontSize = 12.sp)
                    }
                }
            }

            // 3. Blind Randomized A/B (50/50) Per-Model Scorecard
            if (engineMode == PredictionEngineMode.RANDOMIZED_AB || sessionStats.abScorecards.isNotEmpty()) {
                StatsCard(title = "Blind Randomized A/B Scorecard (Per Model vs N-Gram)") {
                    if (sessionStats.abScorecards.isEmpty()) {
                        Text(
                            text = "Swipe or accept next-word predictions in Blind Randomized A/B mode. Each swipe flips a blind 50/50 coin between N-gram (Arm A) and the active GGUF model (Arm B), preserving a separate scorecard for every model you test.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    } else {
                        for ((idx, card) in sessionStats.abScorecards.withIndex()) {
                            if (idx > 0) HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))
                            val shortModel = card.modelLabel.substringBefore(" (")
                            Text(
                                text = "$shortModel  (${card.totalTrials} trials · ${card.totalDisagreedTrials} disagreed · ${card.coldFallbacks} cold)",
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 12.sp,
                                color = MaterialTheme.colorScheme.primary,
                            )
                            val ngRet = card.ngramArm.retentionPct?.let { "${"%.1f".format(it)}%" } ?: "—"
                            val llmRet = card.llmArm.retentionPct?.let { "${"%.1f".format(it)}%" } ?: "—"
                            StatRow(
                                "Overall retention (NG vs LLM)",
                                "$ngRet (n=${card.ngramArm.commits})  vs  $llmRet (n=${card.llmArm.commits})",
                            )
                            val ngDis = card.ngramArm.disagreedRetentionPct?.let { "${"%.1f".format(it)}%" } ?: "—"
                            val llmDis = card.llmArm.disagreedRetentionPct?.let { "${"%.1f".format(it)}%" } ?: "—"
                            val liftStr = card.disagreedLiftPct?.let { " (${"%+.1f".format(it)}%)" } ?: ""
                            StatRow(
                                "Disagreements only (NG vs LLM)",
                                "$ngDis (n=${card.ngramArm.disagreedCommits})  vs  $llmDis (n=${card.llmArm.disagreedCommits})$liftStr",
                            )
                            if (card.ngramArm.nextWordsShown + card.llmArm.nextWordsShown > 0) {
                                val ngNw = card.ngramArm.nextWordAcceptPct?.let { "${"%.1f".format(it)}%" } ?: "—"
                                val llmNw = card.llmArm.nextWordAcceptPct?.let { "${"%.1f".format(it)}%" } ?: "—"
                                StatRow(
                                    "Next-word accept (NG vs LLM)",
                                    "$ngNw (${card.ngramArm.nextWordsAccepted}/${card.ngramArm.nextWordsShown})  vs  $llmNw (${card.llmArm.nextWordsAccepted}/${card.llmArm.nextWordsShown})",
                                )
                            }
                        }
                    }
                }
            }

            // 4. LLM Pipeline & Shadow A/B Telemetry Card
            if (engineMode != PredictionEngineMode.NGRAM_ONLY ||
                sessionStats.shadowTotal > 0 ||
                sessionStats.recentLlmEvalLatenciesMs.isNotEmpty() ||
                sessionStats.llmWarmHits + sessionStats.llmWarmMisses > 0
            ) {
                StatsCard(title = "LLM Pipeline & Shadow A/B Telemetry") {
                    val warmStr = sessionStats.llmWarmHitRatePct?.let {
                        "${"%.1f".format(it)}% (${sessionStats.llmWarmHits}/${sessionStats.llmWarmHits + sessionStats.llmWarmMisses})"
                    } ?: "—"
                    StatRow("Warm logit hit rate", warmStr)
                    val kvStr = sessionStats.kvCacheReusePct?.let {
                        "${"%.1f".format(it)}% (${sessionStats.llmReusedTokens}/${sessionStats.llmTotalTokens} tok)"
                    } ?: "—"
                    StatRow("KV-cache prefix reuse", kvStr)
                    StatRow(
                        "Cold prefill / Inc eval (avg)",
                        if (sessionStats.recentLlmEvalLatenciesMs.isEmpty()) "—"
                        else "${"%.1f".format(sessionStats.avgPrefillMs)} ms / ${"%.1f".format(sessionStats.avgIncEvalMs)} ms (p95 ${"%.1f".format(sessionStats.p95IncEvalMs)})",
                    )
                    StatRow(
                        "JNI scoreWords / CPU per eval",
                        "${if (sessionStats.recentScoreWordsUs.isEmpty()) "—" else "${"%.0f".format(sessionStats.avgScoreWordsUs)} µs"} / " +
                            "${if (sessionStats.recentEvalCpuMs.isEmpty()) "—" else "${"%.1f".format(sessionStats.avgEvalCpuMs)} ms"}",
                    )
                    val agreementStr = sessionStats.shadowAgreementPct?.let {
                        "${"%.1f".format(it)}% (${sessionStats.shadowAgreed}/${sessionStats.shadowTotal})"
                    } ?: "—"
                    StatRow("Shadow A/B Top-1 agreement", agreementStr)
                    if (sessionStats.shadowLlmWins + sessionStats.shadowNgramKept + sessionStats.shadowBothWrong > 0) {
                        StatRow(
                            "Disagreement outcomes",
                            "LLM wins: ${sessionStats.shadowLlmWins} · N-gram: ${sessionStats.shadowNgramKept} · Both wrong: ${sessionStats.shadowBothWrong}",
                        )
                    }
                    if (sessionStats.recentShadowDisagreements.isNotEmpty()) {
                        HorizontalDivider(modifier = Modifier.padding(vertical = 6.dp))
                        Text("Recent Shadow A/B Disagreements", fontWeight = FontWeight.SemiBold, fontSize = 12.sp)
                        Spacer(Modifier.height(2.dp))
                        for (entry in sessionStats.recentShadowDisagreements.take(10)) {
                            val ctxLabel = if (entry.context.isNotEmpty()) "[…${entry.context}] " else ""
                            Text(
                                text = "[${entry.outcome.shortLabel}] ${ctxLabel}NG:${entry.ngramTop1} vs LLM:${entry.llmTop1} (${"%.1f".format(entry.llmEvalMs)}ms)",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.5.sp,
                                lineHeight = 14.5.sp,
                            )
                        }
                    }
                }
            }

            // 4. 1-Tap On-Device Benchmark Card
            StatsCard(title = "On-Device LLM Benchmark") {
                Text(
                    text = "Runs 8 conversational sentences (56 incremental steps + 24-word JNI scoring) on the currently selected GGUF model to measure repeatable latency, KV reuse, CPU cost, and RAM.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = benchmarkProgress ?: "Select any model above and tap Run",
                        style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.weight(1f),
                    )
                    Button(
                        enabled = !benchmarkRunning,
                        onClick = {
                            benchmarkRunning = true
                            benchmarkProgress = "Starting…"
                            scope.launch {
                                val res = nlpManager.runLlmBenchmark { msg ->
                                    benchmarkProgress = msg
                                }
                                benchmarkRunning = false
                                res.onSuccess { b ->
                                    benchmarkProgress = "Done: ${"%.1f".format(b.incEvalAvgMs)}ms avg · PSS ${"%.0f".format(b.memory.pssMb)}MB"
                                    logSizeBytes = PerfLogger.getLogSizeBytes()
                                }.onFailure { err ->
                                    benchmarkProgress = "Failed: ${err.message}"
                                    Toast.makeText(context, "Benchmark failed: ${err.message}", Toast.LENGTH_LONG).show()
                                }
                            }
                        },
                    ) {
                        Text(if (benchmarkRunning) "Running…" else "Run benchmark", fontSize = 12.sp)
                    }
                }
                if (sessionStats.benchmarkHistory.isNotEmpty()) {
                    HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))
                    Text(
                        text = "MODEL          INC(avg/p95)  KV%  PSS/ANON   CPU/w",
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        fontSize = 9.5.sp,
                    )
                    for (b in sessionStats.benchmarkHistory) {
                        val shortName = b.modelLabel.substringBefore(" (").take(13).padEnd(13)
                        Text(
                            text = String.format(
                                Locale.US,
                                "%s %4.1f/%4.1fms %3.0f%% %3.0f/%3.0fMB %4.1fms",
                                shortName,
                                b.incEvalAvgMs,
                                b.incEvalP95Ms,
                                b.kvReusePct,
                                b.memory.pssMb,
                                b.memory.rssAnonMb,
                                b.cpuMsPerWord,
                            ),
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            lineHeight = 14.sp,
                        )
                    }
                }
            }

            // 5. Performance Logging & Export
            SegmentedListColumn(title = "Performance Logging & Export") {
                val count = 5
                SwitchPreference(
                    prefs.llm.perfLoggingEnabled,
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    title = "JSONL + logcat telemetry",
                    summary = "Write structured events to filesDir/logs/perf.jsonl and logcat tag KBoardPerf",
                )
                SwitchPreference(
                    prefs.llm.perfLogIncludeText,
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    title = "Include words in exported JSONL",
                    summary = "Off by default (numeric metrics only); turn on to inspect exact A/B disagreement words",
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    icon = Icons.Default.SaveAlt,
                    title = "Export perf.jsonl…",
                    summary = "Current log size: ${"%.1f".format(logSizeBytes / 1024f)} KB (pullable via adb or SAF)",
                    onClick = {
                        val stamp = SimpleDateFormat("yyyyMMdd_HHmm", Locale.US).format(Date())
                        perfLogExporter.launch("kboard_perf_$stamp.jsonl")
                    },
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(3, count),
                    icon = Icons.Default.ContentCopy,
                    title = "Copy summary report to clipboard",
                    summary = "Markdown table of RAM, latency, KV reuse, Shadow A/B win-rate, and benchmarks",
                    onClick = {
                        val report = PerfLogger.formatSummaryReport(sessionStats)
                        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                        cm?.setPrimaryClip(ClipData.newPlainText("KBoard Perf Report", report))
                        Toast.makeText(context, "Copied performance report", Toast.LENGTH_SHORT).show()
                    },
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(4, count),
                    icon = Icons.Default.Speed,
                    title = "Clear perf.jsonl log file",
                    summary = "Deletes stored JSONL telemetry files on-device",
                    onClick = {
                        PerfLogger.clearLogs()
                        logSizeBytes = 0L
                        Toast.makeText(context, "Cleared perf.jsonl logs", Toast.LENGTH_SHORT).show()
                    },
                )
            }

            // 6. Live Session Performance Card
            StatsCard(title = "Session Performance (Live)") {
                val retentionStr = sessionStats.glideRetentionRatePct?.let { "${"%.1f".format(it)}%" } ?: "—"
                StatRow("Glide Top-1 retention", retentionStr)
                StatRow(
                    "Glide events",
                    "${sessionStats.totalGlideCommits} commits · ${sessionStats.totalGlideBackspaces} undo · ${sessionStats.totalSmartbarReplacements} alt",
                )
                StatRow(
                    "Glide latency (avg / p95)",
                    if (sessionStats.recentGlides.isEmpty()) "—"
                    else "${"%.2f".format(sessionStats.avgGlideMs)} ms / ${"%.2f".format(sessionStats.p95GlideMs)} ms",
                )
                StatRow(
                    "Avg pruned candidates",
                    if (sessionStats.recentGlides.isEmpty()) "—"
                    else "${"%.0f".format(sessionStats.avgPrunedCandidates)} / swipe",
                )
                StatRow(
                    "Tap query latency (avg / p95)",
                    if (sessionStats.recentTapLatenciesMs.isEmpty()) "—"
                    else "${"%.2f".format(sessionStats.avgTapMs)} ms / ${"%.2f".format(sessionStats.p95TapMs)} ms (${sessionStats.totalTapQueries}q)",
                )
                StatRow("Next-word accepts", "${sessionStats.totalNextWordAccepts}")
                Spacer(Modifier.height(6.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End,
                ) {
                    OutlinedButton(onClick = { InferenceDiagnostics.resetSessionStats() }) {
                        Text("Reset session stats", fontSize = 12.sp)
                    }
                }
            }

            // 2. Last Swipe Score Breakdown
            StatsCard(title = "Last Swipe Score Decomposition") {
                val trace = sessionStats.lastGlide
                if (trace == null) {
                    Text(
                        text = "Swipe a word in the preview bar below (or any app) to inspect live per-term log-likelihood scores.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                } else {
                    GlideTraceDetails(trace)
                }
            }

            // 3. Recent Swipes History
            if (sessionStats.recentGlides.isNotEmpty()) {
                StatsCard(title = "Recent Swipes (${sessionStats.recentGlides.size})") {
                    for (item in sessionStats.recentGlides.take(10)) {
                        val top1 = item.topCandidates.getOrNull(0)
                        val top2 = item.topCandidates.getOrNull(1)
                        val margin = if (top1 != null && top2 != null) {
                            "Δ+${"%.2f".format(top1.totalScore - top2.totalScore)} vs ${top2.word}"
                        } else {
                            ""
                        }
                        val ctx = listOfNotNull(item.prevPrevWord, item.prevWord).joinToString(" ")
                        val ctxPrefix = if (ctx.isNotEmpty()) "[$ctx] " else ""
                        Text(
                            text = "${ctxPrefix}${top1?.word ?: "?"}  (${"%.1f".format(item.inferenceTimeMs)}ms · ${item.prunedCandidateCount}c · $margin)",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            lineHeight = 15.sp,
                        )
                    }
                }
            }

            // 4. Last Tap / Next-Word Query
            sessionStats.lastTap?.let { tap ->
                StatsCard(title = if (tap.isNextWordMode) "Last Next-Word Prediction" else "Last Tap Query") {
                    val ctx = listOfNotNull(tap.prevPrevWord, tap.prevWord).joinToString(" ")
                    StatRow("Input", if (tap.input.isEmpty()) "(after space)" else "\"${tap.input}\"")
                    if (ctx.isNotEmpty()) StatRow("Context", ctx)
                    StatRow("Latency", "${"%.2f".format(tap.inferenceTimeMs)} ms")
                    StatRow("Top results", tap.topResults.joinToString(", ").ifEmpty { "(none)" })
                }
            }

            // 5. Live HUD + Classifier Weights
            SegmentedListColumn(title = "Live Diagnostics & Glide Weights") {
                val count = 6
                SwitchPreference(
                    prefs.glide.showLiveDiagnosticsHud,
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    title = "Live glide diagnostics HUD",
                    summary = "Overlay latency, context, and top-3 score breakdown above the keyboard in any app",
                )
                DialogSliderPreference(
                    prefs.glide.freqPriorWeightPercent,
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    title = "Dictionary prior weight",
                    valueLabel = { "${"%.2f".format(it / 100f)} (default 4.20)" },
                    min = 0,
                    max = 800,
                    stepIncrement = 20,
                )
                DialogSliderPreference(
                    prefs.glide.contextBoostScalePercent,
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    title = "N-gram & personal LM scale",
                    valueLabel = { "${"%.2f".format(it / 100f)}× (default 1.00×)" },
                    min = 0,
                    max = 200,
                    stepIncrement = 10,
                )
                DialogSliderPreference(
                    prefs.glide.turnCoverageWeightPercent,
                    shapes = ListItemDefaults.segmentedShapes(3, count),
                    title = "Turning-point precision weight",
                    valueLabel = { "${"%.2f".format(it / 100f)} (default 0.80)" },
                    min = 0,
                    max = 200,
                    stepIncrement = 10,
                )
                DialogSliderPreference(
                    prefs.glide.acronymPenaltyPercent,
                    shapes = ListItemDefaults.segmentedShapes(4, count),
                    title = "Unlearned acronym penalty",
                    valueLabel = { "${"%.2f".format(it / 100f)} (default 2.40)" },
                    min = 0,
                    max = 500,
                    stepIncrement = 20,
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(5, count),
                    icon = Icons.Default.RestartAlt,
                    title = "Reset classifier weights to defaults",
                    summary = "freq=4.20 · context=1.00× · turns=0.80 · acronym=2.40",
                    onClick = {
                        scope.launch {
                            prefs.glide.freqPriorWeightPercent.set(420)
                            prefs.glide.contextBoostScalePercent.set(100)
                            prefs.glide.turnCoverageWeightPercent.set(80)
                            prefs.glide.acronymPenaltyPercent.set(240)
                            Toast.makeText(context, "Weights reset to defaults", Toast.LENGTH_SHORT).show()
                        }
                    },
                )
            }

            // 6. Language Model & Dictionary Inspector
            val stats = lmStats
            StatsCard(title = "Language Model Inspector (${activeSubtype.primaryLocale.language.uppercase()})") {
                StatRow("Active dictionary words", "$dictSize")
                StatRow("Suppressed words", "$suppressedCount")
                if (stats != null) {
                    StatRow(
                        "Bundled n-grams",
                        "${stats.bundledBigramContextCount} bigram ctx · ${stats.bundledTrigramContextCount} trigram ctx",
                    )
                    StatRow("Personal unigrams", "${stats.unigramCount}")
                    StatRow("Personal bigrams", "${stats.bigramEdgeCount} edges (${stats.bigramContextCount} ctx)")
                    StatRow("Personal trigrams", "${stats.trigramEdgeCount} edges (${stats.trigramContextCount} ctx)")

                    if (stats.topUnigrams.isNotEmpty()) {
                        HorizontalDivider(modifier = Modifier.padding(vertical = 6.dp))
                        Text("Top learned words", fontWeight = FontWeight.SemiBold, fontSize = 12.sp)
                        Text(
                            text = stats.topUnigrams.joinToString("  ·  ") { (w, c) -> "$w (${"%.1f".format(c)})" },
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            lineHeight = 16.sp,
                        )
                    }
                    if (stats.topBigrams.isNotEmpty()) {
                        HorizontalDivider(modifier = Modifier.padding(vertical = 6.dp))
                        Text("Top learned bigrams", fontWeight = FontWeight.SemiBold, fontSize = 12.sp)
                        Text(
                            text = stats.topBigrams.joinToString("\n") { (a, b, c) ->
                                "$a → $b  (${"%.1f".format(c)})"
                            },
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            lineHeight = 15.sp,
                        )
                    }
                    if (stats.topTrigrams.isNotEmpty()) {
                        HorizontalDivider(modifier = Modifier.padding(vertical = 6.dp))
                        Text("Top learned trigrams", fontWeight = FontWeight.SemiBold, fontSize = 12.sp)
                        Text(
                            text = stats.topTrigrams.joinToString("\n") { (ctx, w, c) ->
                                "$ctx → $w  (${"%.1f".format(c)})"
                            },
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            lineHeight = 15.sp,
                        )
                    }
                }
            }

            // 7. Personal LM Actions
            SegmentedListColumn(title = "Personal Model Maintenance") {
                val count = 3
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    icon = Icons.Default.Refresh,
                    title = "Refresh model stats",
                    onClick = { refreshTrigger++ },
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    icon = Icons.Default.ContentCopy,
                    title = "Copy personal LM JSON to clipboard",
                    summary = "Inspect or back up your learned unigrams, bigrams, and trigrams",
                    onClick = {
                        scope.launch {
                            val jsonStr = nlpManager.exportPersonalModelJson(activeSubtype)
                            val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                            cm?.setPrimaryClip(ClipData.newPlainText("KBoard Personal LM", jsonStr))
                            Toast.makeText(
                                context,
                                "Copied personal LM (${jsonStr.length / 1024} KB)",
                                Toast.LENGTH_SHORT,
                            ).show()
                        }
                    },
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    icon = Icons.Default.DeleteForever,
                    title = "Reset personal language model",
                    summary = "Clears learned unigrams, bigrams, and trigrams for ${activeSubtype.primaryLocale.language.uppercase()}",
                    onClick = { confirmResetLm = true },
                )
            }
        }
    }
}

@Composable
private fun GlideTraceDetails(trace: GlideSwipeTrace) {
    val ctx = listOfNotNull(trace.prevPrevWord, trace.prevWord).joinToString(" ").ifEmpty { "none" }
    Text(
        text = "${"%.2f".format(trace.inferenceTimeMs)} ms · ${trace.prunedCandidateCount} cands · " +
            "${trace.rawPointCount} pts · ${"%.1f".format(trace.pathLengthInRadii)}r · " +
            "${trace.turningPointCount} turns · ctx=[$ctx]",
        fontFamily = FontFamily.Monospace,
        fontSize = 11.sp,
        color = MaterialTheme.colorScheme.primary,
    )
    Spacer(Modifier.height(6.dp))
    Text(
        text = "WORD        TOT  GEOM  TURN  FREQ   LM   LLM  ACRO",
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Bold,
        fontSize = 9.5.sp,
    )
    for (c in trace.topCandidates) {
        val wordCol = c.word.take(10).padEnd(10)
        val line = String.format(
            "%s %+5.1f %+5.1f %+5.1f %+5.1f %+4.1f %+5.1f %5.1f",
            wordCol,
            c.totalScore,
            c.geometryTerm,
            c.turnTerm,
            c.freqTerm,
            c.lmBoostTerm,
            c.llmBoostTerm,
            -c.acronymPenalty,
        )
        Text(
            text = line,
            fontFamily = FontFamily.Monospace,
            fontSize = 10.sp,
            lineHeight = 14.sp,
        )
    }
    if (trace.topCandidates.isNotEmpty()) {
        val top = trace.topCandidates.first()
        Spacer(Modifier.height(4.dp))
        Text(
            text = "#1 geom detail: sh=${"%+.2f".format(top.shapeTerm)} loc=${"%+.2f".format(top.locTerm)} " +
                "end=${"%+.2f".format(top.extremityTerm)} len=${"%+.2f".format(top.lengthTerm)} cov=${"%+.2f".format(top.coverageTerm)}",
            fontFamily = FontFamily.Monospace,
            fontSize = 10.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun StatsCard(
    title: String,
    content: @Composable () -> Unit,
) {
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
        ),
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
                color = MaterialTheme.colorScheme.primary,
            )
            Spacer(Modifier.height(8.dp))
            content()
        }
    }
}

@Composable
private fun StatRow(label: String, value: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = value,
            fontFamily = FontFamily.Monospace,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}

private fun resolveDisplayName(context: Context, uri: Uri): String {
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
        if (cursor.moveToFirst()) {
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0) {
                val name = cursor.getString(idx)
                if (!name.isNullOrBlank()) return name
            }
        }
    }
    return uri.lastPathSegment?.substringAfterLast('/')?.ifBlank { "custom.gguf" } ?: "custom.gguf"
}
