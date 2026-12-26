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
import android.widget.Toast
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
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.RestartAlt
import androidx.compose.material3.AlertDialog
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
import dev.patrickgold.florisboard.ime.nlp.latin.PersonalLanguageModel
import dev.patrickgold.florisboard.nlpManager
import dev.patrickgold.florisboard.subtypeManager
import dev.patrickgold.jetpref.datastore.ui.DialogSliderPreference
import dev.patrickgold.jetpref.datastore.ui.ExperimentalJetPrefDatastoreUi
import dev.patrickgold.jetpref.datastore.ui.Preference
import dev.patrickgold.jetpref.datastore.ui.SwitchPreference
import kotlinx.coroutines.launch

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
    var lmStats by remember { mutableStateOf<PersonalLanguageModel.StatsSnapshot?>(null) }
    var dictSize by remember { mutableIntStateOf(0) }
    var suppressedCount by remember { mutableIntStateOf(0) }
    var refreshTrigger by remember { mutableIntStateOf(0) }
    var confirmResetLm by remember { mutableStateOf(false) }

    LaunchedEffect(activeSubtype, refreshTrigger, sessionStats.totalGlideCommits, sessionStats.totalTapQueries) {
        lmStats = nlpManager.snapshotPersonalStats(activeSubtype, topLimit = 12)
        dictSize = nlpManager.getDictionarySize(activeSubtype)
        suppressedCount = nlpManager.getSuppressedWords().size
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
            // 1. Live Session Performance Card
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
        text = "WORD          TOT   GEOM   TURN   FREQ    LM   ACRO",
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Bold,
        fontSize = 10.sp,
    )
    for (c in trace.topCandidates) {
        val wordCol = c.word.take(12).padEnd(12)
        val line = String.format(
            "%s %+5.2f  %+5.2f  %+5.2f  %+5.2f %+5.2f  %5.2f",
            wordCol,
            c.totalScore,
            c.geometryTerm,
            c.turnTerm,
            c.freqTerm,
            c.lmBoostTerm,
            -c.acronymPenalty,
        )
        Text(
            text = line,
            fontFamily = FontFamily.Monospace,
            fontSize = 10.5.sp,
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
