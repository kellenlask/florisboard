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
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchLayer
import dev.patrickgold.florisboard.ime.nlp.WordSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.latin.PersonalLanguageModel
import dev.patrickgold.florisboard.inferFlorisApplication
import dev.patrickgold.florisboard.nlpManager
import dev.patrickgold.florisboard.subtypeManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.k3lp.lib.text.K3String
import kotlin.math.min

/**
 * Handles the [GlideTypingClassifier]. Links gesture pointer tracking on `keyboard3`
 * with [StatisticalGlideTypingClassifier], [ImeController], and [NlpManager].
 */
class GlideTypingManager(context: Context) : GlideTypingGesture.Listener {
    companion object {
        private const val MAX_SUGGESTION_COUNT = 8
    }

    private val prefs by FlorisPreferenceStore
    private val appContext = context.inferFlorisApplication()
    private val imeController get() = appContext.imeController
    private val nlpManager by context.nlpManager()
    private val subtypeManager by context.subtypeManager()

    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
    private val classifierMutex = Mutex()
    private val glideTypingClassifier = StatisticalGlideTypingClassifier(context)
    private var lastGlideKeys: List<GlideKey> = emptyList()
    private var lastSubtype: Subtype? = null
    private var previewJob: Job? = null
    private var lastTime = System.currentTimeMillis()
    @Volatile
    private var llmPrecomputedForSwipe = false

    // Lightweight synchronized point buffer: avoids launching a coroutine per 120-240Hz touch sample
    // and guarantees strict FIFO point ordering across preview refreshes and lift-off.
    private class PointBatch(
        val xs: FloatArray,
        val ys: FloatArray,
        val forced: BooleanArray,
        val size: Int,
    )

    private val pendingPointsLock = Any()
    private var pendingX = FloatArray(128)
    private var pendingY = FloatArray(128)
    private var pendingForce = BooleanArray(128)
    private var pendingCount = 0

    private fun appendPendingPoint(x: Float, y: Float, force: Boolean) {
        synchronized(pendingPointsLock) {
            if (pendingCount >= pendingX.size) {
                if (pendingX.size >= 2048) {
                    if (force) {
                        val last = pendingCount - 1
                        pendingX[last] = x
                        pendingY[last] = y
                        pendingForce[last] = true
                    }
                    return
                }
                val newCap = pendingX.size * 2
                pendingX = pendingX.copyOf(newCap)
                pendingY = pendingY.copyOf(newCap)
                pendingForce = pendingForce.copyOf(newCap)
            }
            pendingX[pendingCount] = x
            pendingY[pendingCount] = y
            pendingForce[pendingCount] = force
            pendingCount++
        }
    }

    private fun takePendingBatch(): PointBatch? {
        synchronized(pendingPointsLock) {
            val n = pendingCount
            if (n == 0) return null
            val batch = PointBatch(
                xs = pendingX.copyOf(n),
                ys = pendingY.copyOf(n),
                forced = pendingForce.copyOf(n),
                size = n,
            )
            pendingCount = 0
            return batch
        }
    }

    private fun clearPendingPoints() {
        synchronized(pendingPointsLock) {
            pendingCount = 0
        }
    }

    private fun feedBatchToClassifier(batch: PointBatch?) {
        if (batch == null) return
        for (i in 0 until batch.size) {
            glideTypingClassifier.addGesturePoint(batch.xs[i], batch.ys[i], batch.forced[i])
        }
    }

    override fun onGlideComplete(data: GlideTypingGesture.Detector.PointerData) {
        previewJob?.cancel()
        llmPrecomputedForSwipe = false
        val finalBatch = takePendingBatch()
        val maxSuggestions = prefs.suggestion.maxSuggestionCount.get().coerceIn(3, 8)
        updateSuggestionsAsync(maxSuggestions, commit = true, batch = finalBatch) {
            glideTypingClassifier.clear()
        }
    }

    override fun onGlideCancelled() {
        previewJob?.cancel()
        llmPrecomputedForSwipe = false
        clearPendingPoints()
        scope.launch {
            classifierMutex.withLock {
                glideTypingClassifier.clear()
            }
        }
    }

    override fun onGlideAddPoint(point: GlideTypingGesture.Detector.Position) {
        if (!llmPrecomputedForSwipe) {
            llmPrecomputedForSwipe = true
            nlpManager.precomputeLlmContext(imeController.snapshotState().content.surroundingText.textBefore)
        }
        appendPendingPoint(point.x, point.y, force = false)

        val time = System.currentTimeMillis()
        if (
            prefs.glide.showPreview.get() &&
            time - lastTime > prefs.glide.previewRefreshDelay.get() &&
            previewJob?.isActive != true
        ) {
            previewJob = updateSuggestionsAsync(1, commit = false, batch = null) {}
            lastTime = time
        }
    }

    fun onGlideAddFinalPoint(point: GlideTypingGesture.Detector.Position) {
        appendPendingPoint(point.x, point.y, force = true)
    }

    /**
     * Updates the layout of the internal gesture classifier from a `keyboard3` [TouchLayer]
     * and the current keyboard pixel dimensions.
     */
    fun setLayout(
        touchLayer: TouchLayer,
        keyboardWidthPx: Float,
        keyboardHeightPx: Float,
        subtype: Subtype = subtypeManager.activeSubtype,
    ) {
        if (keyboardWidthPx <= 0f || keyboardHeightPx <= 0f || touchLayer.keys.isEmpty()) {
            return
        }
        val glideKeys = buildList {
            for (touchKey in touchLayer.keys) {
                if (touchKey.attrs.gap || touchKey.attrs.layerId != null) continue
                val outputStr = (touchKey.attrs.output as? K3String)?.toText() ?: continue
                if (outputStr.length == 1) {
                    val ch = outputStr[0].lowercaseChar()
                    if (ch.isLetter()) {
                        add(
                            GlideKey(
                                code = ch.code,
                                centerX = touchKey.bounds.center.x * keyboardWidthPx,
                                centerY = touchKey.bounds.center.y * keyboardHeightPx,
                                width = touchKey.bounds.width * keyboardWidthPx,
                                height = touchKey.bounds.height * keyboardHeightPx,
                            )
                        )
                    }
                }
            }
        }
        if (glideKeys.isNotEmpty()) {
            lastGlideKeys = glideKeys
            lastSubtype = subtype
            scope.launch {
                classifierMutex.withLock {
                    glideTypingClassifier.setLayout(glideKeys, subtype)
                }
            }
        }
    }

    fun refreshDictionary() {
        val subtype = lastSubtype ?: subtypeManager.activeSubtype
        scope.launch {
            classifierMutex.withLock {
                glideTypingClassifier.setWordData(subtype)
            }
        }
    }

    fun onLanguageModelUpdated() {
        scope.launch {
            classifierMutex.withLock {
                glideTypingClassifier.invalidateSuggestionCache()
            }
        }
    }

    /**
     * Asks gesture classifier for suggestions and then passes that on to the smartbar.
     * Also commits the most confident suggestion if [commit] is set. All happens on an async executor.
     * NB: only fetches [MAX_SUGGESTION_COUNT] suggestions.
     *
     * @param callback Called when this function completes. Takes a boolean, which indicates if suggestions
     * were successfully set.
     */
    private fun updateSuggestionsAsync(
        maxSuggestionsToShow: Int,
        commit: Boolean,
        batch: PointBatch?,
        callback: (Boolean) -> Unit,
    ): Job {
        val textBefore = imeController.snapshotState().content.surroundingText.textBefore
        val (prevPrevWord, prevWord) = PersonalLanguageModel.extractContextWordsForGlide(textBefore)
        return scope.launch(Dispatchers.Default) {
            val suggestions = classifierMutex.withLock {
                // On preview (commit=false), drain pending points inside the lock so cancellation
                // can never drop points. On commit=true, feed the snapshot taken at lift-off so a
                // subsequent swipe's points cannot bleed into the completed gesture.
                val pointsToFeed = if (commit) batch else takePendingBatch()
                feedBatchToClassifier(pointsToFeed)
                if (!glideTypingClassifier.ready) {
                    // Try refreshing word data in case preload just finished
                    glideTypingClassifier.setWordData(subtypeManager.activeSubtype)
                }
                if (!glideTypingClassifier.ready) {
                    callback.invoke(false)
                    return@launch
                }
                glideTypingClassifier.getSuggestions(
                    maxSuggestionCount = MAX_SUGGESTION_COUNT,
                    gestureCompleted = commit,
                    previousWord = prevWord,
                    prevPrevWord = prevPrevWord,
                    contextText = textBefore,
                ).also {
                    callback.invoke(true)
                }
            }

            withContext(Dispatchers.Main) {
                val startIndex = 1.coerceAtMost(min(commit.compareTo(false), suggestions.size))
                val endIndex = maxSuggestionsToShow.coerceAtMost(suggestions.size)
                val suggestionList = if (startIndex < endIndex) {
                    suggestions.subList(startIndex, endIndex).map { word ->
                        WordSuggestionCandidate(
                            text = imeController.fixCase(word),
                            confidence = 1.0,
                        )
                    }
                } else {
                    emptyList()
                }

                if (commit && suggestions.isNotEmpty()) {
                    val topWord = suggestions.first()
                    imeController.updateState {
                        commitGesture(topWord)
                    }
                    val emojiExtras = nlpManager.getContextualEmojiSuggestions(topWord, maxCount = 2)
                    if (emojiExtras.isNotEmpty()) {
                        val wordSlots = (maxSuggestionsToShow - emojiExtras.size).coerceAtLeast(2)
                        nlpManager.suggestDirectly(suggestionList.take(wordSlots) + emojiExtras)
                        return@withContext
                    }
                }
                nlpManager.suggestDirectly(suggestionList)
            }
        }
    }
}
