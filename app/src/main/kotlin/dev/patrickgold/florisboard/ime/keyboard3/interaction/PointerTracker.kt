/*
 * Copyright (C) 2026 The FlorisBoard Contributors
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

package dev.patrickgold.florisboard.ime.keyboard3.interaction

import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.changedToDown
import androidx.compose.ui.input.pointer.changedToUp
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.util.fastAll
import androidx.compose.ui.util.fastCoerceAtLeast
import androidx.compose.ui.util.fastCoerceIn
import androidx.compose.ui.util.fastFold
import androidx.compose.ui.util.fastForEach
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.glideTypingManager
import dev.patrickgold.florisboard.nlpManager
import dev.patrickgold.florisboard.subtypeManager
import dev.patrickgold.florisboard.ime.keyboard3.ImeActions
import dev.patrickgold.florisboard.ime.keyboard3.ImeController
import dev.patrickgold.florisboard.ime.keyboard3.LocalImeController
import dev.patrickgold.florisboard.ime.keyboard3.isTextLayer
import dev.patrickgold.florisboard.ime.keyboard3.touch.InputShiftState
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchKey
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchKeyboard
import dev.patrickgold.florisboard.ime.text.gestures.GlideTypingGesture
import dev.patrickgold.florisboard.ime.text.gestures.GlideTypingManager
import dev.patrickgold.florisboard.ime.text.gestures.SwipeAction
import dev.patrickgold.florisboard.ime.text.key.KeyVariation
import dev.patrickgold.jetpref.datastore.model.collectAsState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.getAndUpdate
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.k3lp.lib.text.K3String
import org.k3lp.model.K3Model
import org.k3lp.model.layer.K3LayerId
import kotlin.math.abs
import kotlin.math.pow
import kotlin.time.Duration

data class GlidePoint(
    val position: Offset,
    val timestampMs: Long,
)

sealed interface TrackedPointer {
    val id: PointerId
    val down: PointerInputChange
    val downKey: TouchKey

    data class Peek(
        override val id: PointerId,
        override val down: PointerInputChange,
        override val downKey: TouchKey,
        val downLayerId: K3LayerId,
        val downInputShiftState: InputShiftState,
        val peekLayerId: K3LayerId,
        val peekKey: TouchKey?,
        val peekLine: PeekLine?,
        val peekMustSwitchBack: Boolean,
    ) : TrackedPointer

    data class Output(
        override val id: PointerId,
        override val down: PointerInputChange,
        override val downKey: TouchKey,
        val longPress: LongPress,
        val repeatJob: Job?,
    ) : TrackedPointer

    data class Glide(
        override val id: PointerId,
        override val down: PointerInputChange,
        override val downKey: TouchKey,
        val points: List<GlidePoint>,
    ) : TrackedPointer

    data class SpaceBarCursor(
        override val id: PointerId,
        override val down: PointerInputChange,
        override val downKey: TouchKey,
        val lastAnchorX: Float,
    ) : TrackedPointer
}

data class TrackedMultiTapSeq(
    val touchKey: TouchKey,
    val multiTapIndex: Int,
    val commitJob: Job?,
    val commit: suspend () -> Unit,
    val cycleNext: suspend () -> Unit,
)

data class PeekLine(
    val start: Offset,
    val end: Offset,
)

private data class LastUpKey(
    val touchKey: TouchKey,
    val uptimeMillis: Long,
)

// TODO the sync of this class is a bit messy
class PointerTracker(
    val touchKeyboard: TouchKeyboard,
    val imeController: ImeController,
    val interactionController: InteractionController,
    val glideTypingManager: GlideTypingManager,
    val glideEnabled: Boolean,
    val showSimplePopups: Boolean,
    val peekDistanceSqMin: Float,
    val spaceBarCursorLeftEnabled: Boolean,
    val spaceBarCursorRightEnabled: Boolean,
    val spaceBarScrubDeadzonePx: Float,
    val spaceBarScrubStepPx: Float,
    val glideTriggerKeyWidthFactor: Float = DEFAULT_GLIDE_KEY_WIDTH_FACTOR,
    val adaptiveHitboxesEnabled: Boolean = false,
    val nextLetterWeightsProvider: (String) -> FloatArray? = { null },
) {
    private val spaceBarCursorEnabled: Boolean
        get() = spaceBarCursorLeftEnabled || spaceBarCursorRightEnabled
    companion object {
        private const val GLIDE_MAX_DETECT_TIME_MS = 500L
        private const val GLIDE_MIN_VELOCITY_PX_PER_MS = 0.08f
        private const val DEFAULT_GLIDE_KEY_WIDTH_FACTOR = 0.72f
        private const val MAX_TRAIL_POINTS = 256

        // Spacebar cursor scrub activation guardrails so bottom-row letter taps/swipes never misfire:
        // - Ignore initial touches in the top 32% of the spacebar (right under c/v/b/n/m)
        // - Ignore initial touches in the outer 8% left/right edges (near comma/period)
        // - Require a clearly horizontal drag (|dx| >= 1.6 * |dy|) staying inside the spacebar row
        internal const val SPACE_BAR_SCRUB_TOP_INSET_FRACTION = 0.32f
        internal const val SPACE_BAR_SCRUB_SIDE_INSET_FRACTION = 0.08f
        internal const val SPACE_BAR_SCRUB_HORIZONTAL_RATIO = 1.6f

        internal fun shouldActivateSpaceBarScrub(
            downNormX: Float,
            downNormY: Float,
            moveNormY: Float,
            keyBounds: Rect,
            dxPx: Float,
            dyPx: Float,
            deadzonePx: Float,
        ): Boolean {
            val minScrubY = keyBounds.top + keyBounds.height * SPACE_BAR_SCRUB_TOP_INSET_FRACTION
            val minScrubX = keyBounds.left + keyBounds.width * SPACE_BAR_SCRUB_SIDE_INSET_FRACTION
            val maxScrubX = keyBounds.right - keyBounds.width * SPACE_BAR_SCRUB_SIDE_INSET_FRACTION
            if (downNormY < minScrubY) return false
            if (downNormX < minScrubX || downNormX > maxScrubX) return false
            if (moveNormY < keyBounds.top) return false
            val absDx = abs(dxPx)
            val absDy = abs(dyPx)
            return absDx >= deadzonePx && absDx >= absDy * SPACE_BAR_SCRUB_HORIZONTAL_RATIO
        }
    }

    private val mutationGuard = Mutex()

    val trackedPeekPointer: StateFlow<TrackedPointer.Peek?>
        field = MutableStateFlow(null)

    val trackedOutputPointer: StateFlow<TrackedPointer.Output?>
        field = MutableStateFlow(null)

    val trackedGlidePointer: StateFlow<TrackedPointer.Glide?>
        field = MutableStateFlow(null)

    val trackedSpaceBarCursorPointer: StateFlow<TrackedPointer.SpaceBarCursor?>
        field = MutableStateFlow(null)

    val fadingGlidePoints: StateFlow<List<GlidePoint>>
        field = MutableStateFlow(emptyList())

    val trackedMultiTapSeq: StateFlow<TrackedMultiTapSeq?>
        field = MutableStateFlow(null)

    private val pendingGlidePoints = ArrayList<GlidePoint>(32)
    private var lastUpKeyState: LastUpKey? = null

    suspend fun mutateLocked(action: suspend PointerTracker.() -> Unit) {
        mutationGuard.withLock { action() }
    }

    private fun isSpaceBarKey(key: TouchKey): Boolean {
        return key.isSuitableForSpaceBarDisplayOverride ||
            (key.attrs.output as? K3String)?.toText() == " "
    }

    private fun isGlideAllowedForDownKey(downLayerId: K3LayerId, downKey: TouchKey): Boolean {
        if (!glideEnabled || !downLayerId.isTextLayer()) return false
        val state = imeController.snapshotState()
        if (state.editor.info.isRawInputEditor || state.flags.keyVariation == KeyVariation.PASSWORD) return false
        if (downKey.attrs.gap || downKey.attrs.layerId != null) return false
        val outputStr = (downKey.attrs.output as? K3String)?.toText() ?: return false
        return outputStr.length == 1 && outputStr[0].isLetter()
    }

    context(scope: CoroutineScope)
    suspend fun handleDown(down: PointerInputChange, size: IntSize) {
        val lastUpKey = lastUpKeyState

        trackedGlidePointer.value?.let {
            cancelGlide()
        }
        trackedSpaceBarCursorPointer.value?.let {
            trackedSpaceBarCursorPointer.value = null
        }
        trackedPeekPointer.value?.let { trackedPointer ->
            if (trackedPointer.peekKey != null) {
                handleUp(down.copy(id = trackedPointer.id), size)
            }
        }
        trackedOutputPointer.value?.let { trackedPointer ->
            handleUp(down.copy(id = trackedPointer.id), size)
        }
        pendingGlidePoints.clear()

        val imeState = imeController.snapshotState()
        val downLayerId = imeState.touchLayerId
        val normDownPos = down.position.normalized(size)
        val downKey = if (
            adaptiveHitboxesEnabled &&
            downLayerId.isTextLayer() &&
            !imeState.editor.info.isRawInputEditor &&
            imeState.flags.keyVariation == KeyVariation.NORMAL
        ) {
            val prefix = extractTrailingLetters(imeState.content.surroundingText.textBefore)
            touchKeyboard.findKeyAdaptive(downLayerId, normDownPos, nextLetterWeightsProvider(prefix))
        } else {
            touchKeyboard.findKey(downLayerId, normDownPos)
        } ?: return

        val timingOptions = interactionController.activeTimingOptions.value
        val keyRepeatTimeout = timingOptions.getKeyRepeatTimeout(downKey.attrs.output)
        val keyRepeatDelay = timingOptions.getKeyRepeatDelay(downKey.attrs.output)
        val longPressTimeout = timingOptions.getLongPressTimeout(downKey.attrs.output)
        val doubleTapTimeout = timingOptions.doubleTapTimeout

        val peekLayerId = downKey.attrs.layerId
        if (peekLayerId != null) {
            // this is a peek key action
            trackedMultiTapSeq.value?.let { multiTapSeq ->
                multiTapSeq.commit()
            }
            val downInputShiftState: InputShiftState
            imeController.updateState {
                downInputShiftState = state.flags.inputShiftState
                if (downKey.isShiftKey) {
                    val isDoubleTap = lastUpKey != null && lastUpKey.touchKey.isShiftKey &&
                        (down.uptimeMillis - lastUpKey.uptimeMillis) < doubleTapTimeout.inWholeMilliseconds
                    cycleInputShiftState(isDoubleTap)
                } else {
                    switchTouchLayer(peekLayerId)
                }
            }
            trackedPeekPointer.value = TrackedPointer.Peek(
                id = down.id,
                down = down,
                downKey = downKey,
                downLayerId = downLayerId,
                downInputShiftState = downInputShiftState,
                peekLayerId = peekLayerId,
                peekKey = null,
                peekLine = null,
                peekMustSwitchBack = false,
            )
            interactionController.performFeedback(InteractionKind.KeyPress)
        } else {
            if (isGlideAllowedForDownKey(downLayerId, downKey)) {
                pendingGlidePoints.add(GlidePoint(down.position, System.currentTimeMillis()))
            }
            trackedOutputPointer.value = TrackedPointer.Output(
                id = down.id,
                down = down,
                downKey = downKey,
                longPress = if (downKey.isSuitableForPopup) {
                    val anchorBounds = downKey.bounds.let { bounds ->
                        // TODO this is only tested for PHONE_PORTRAIT, test+fix other form factors!
                        val w = 0.1f
                        val h = bounds.height * 0.9f
                        val x = bounds.bottomCenter.x - w / 2f
                        val y = bounds.bottom - h * 2.3f
                        Rect(
                            offset = Offset(x, y),
                            size = Size(w, h),
                        )
                    }
                    LongPress(
                        anchorBounds = anchorBounds,
                        simpleBounds = if (showSimplePopups && downKey.isSuitableForSimplePopup) {
                            anchorBounds.copy(
                                bottom = anchorBounds.bottom + anchorBounds.height * 1.2f,
                            )
                        } else Rect.Zero,
                        simpleLabel = downKey.display,
                        simpleIndicateExtended = downKey.isSuitableForExtendedPopup,
                        extendedBounds = Rect.Zero,
                        extendedKeys = downKey.extendedPopupKeys,
                        extendedFocusedIndex = 0,
                        extendedJob = if (downKey.isSuitableForExtendedPopup) {
                            launchExtendedLongPressJob(longPressTimeout)
                        } else null,
                    )
                } else LongPress.None,
                repeatJob = if (downKey.isRepeatable && !(isSpaceBarKey(downKey) && spaceBarCursorEnabled)) {
                    scope.launch {
                        delay(keyRepeatTimeout)
                        while (isActive) {
                            imeController.updateState {
                                downKey.attrs.output?.let { emit(it) }
                            }
                            interactionController.performFeedback(InteractionKind.KeyRepeat)
                            delay(keyRepeatDelay)
                        }
                    }
                } else null,
            )
            trackedMultiTapSeq.value.let { multiTapSeq ->
                if (multiTapSeq != null) {
                    if (multiTapSeq.touchKey !== downKey) {
                        multiTapSeq.commit()
                    } else if (downKey.multiTapKeys.isNotEmpty()) {
                        multiTapSeq.cycleNext()
                    }
                } else if (downKey.multiTapKeys.isNotEmpty()) {
                    val commit = suspend commit@{
                        val multiTapSeq = trackedMultiTapSeq.value ?: return@commit
                        val multiTapKey = multiTapSeq.touchKey.multiTapKeys.getOrNull(multiTapSeq.multiTapIndex)
                            ?: return@commit
                        val output = multiTapKey.data.output ?: return@commit
                        imeController.updateState {
                            emit(output)
                        }
                        trackedMultiTapSeq.value = null
                    }
                    val cycleNext = suspend cycleNext@{
                        val multiTapSeq = trackedMultiTapSeq.value ?: return@cycleNext
                        multiTapSeq.commitJob?.cancel()
                        val newIndex = (multiTapSeq.multiTapIndex + 1) % multiTapSeq.touchKey.multiTapKeys.size.fastCoerceAtLeast(1)
                        trackedMultiTapSeq.value = multiTapSeq.copy(
                            multiTapIndex = newIndex,
                            commitJob = null,
                        )
                    }
                    trackedMultiTapSeq.value = TrackedMultiTapSeq(
                        touchKey = downKey,
                        multiTapIndex = 0,
                        commitJob = null,
                        commit = commit,
                        cycleNext = cycleNext,
                    )
                }
            }
            interactionController.performFeedback(InteractionKind.KeyPress)
        }
    }

    @OptIn(ExperimentalComposeUiApi::class)
    suspend fun handleMove(move: PointerInputChange, size: IntSize) {
        val nowMs = System.currentTimeMillis()

        trackedSpaceBarCursorPointer.value?.takeIf { it.id == move.id }?.let { trackedCursor ->
            val dx = move.position.x - trackedCursor.lastAnchorX
            val steps = (dx / spaceBarScrubStepPx).toInt()
            if (steps != 0) {
                val moveRight = steps > 0
                val allowed = if (moveRight) spaceBarCursorRightEnabled else spaceBarCursorLeftEnabled
                if (allowed) {
                    imeController.updateState {
                        moveCursorHorizontally(steps)
                    }
                    interactionController.performFeedback(InteractionKind.KeyRepeat)
                }
                trackedSpaceBarCursorPointer.value = trackedCursor.copy(
                    lastAnchorX = trackedCursor.lastAnchorX + steps * spaceBarScrubStepPx,
                )
            }
            return
        }

        trackedGlidePointer.value?.takeIf { it.id == move.id }?.let { trackedGlide ->
            val updatedPoints = ArrayList<GlidePoint>(trackedGlide.points.size + move.historical.size + 1)
            updatedPoints.addAll(trackedGlide.points)
            move.historical.fastForEach { hist ->
                updatedPoints.add(GlidePoint(hist.position, nowMs))
                glideTypingManager.onGlideAddPoint(
                    GlideTypingGesture.Detector.Position(hist.position.x, hist.position.y)
                )
            }
            updatedPoints.add(GlidePoint(move.position, nowMs))
            glideTypingManager.onGlideAddPoint(
                GlideTypingGesture.Detector.Position(move.position.x, move.position.y)
            )
            val trimmed = if (updatedPoints.size > MAX_TRAIL_POINTS) {
                updatedPoints.subList(updatedPoints.size - MAX_TRAIL_POINTS, updatedPoints.size).toList()
            } else {
                updatedPoints
            }
            trackedGlidePointer.value = trackedGlide.copy(points = trimmed)
            return
        }

        trackedPeekPointer.value?.takeIf { it.id == move.id }?.let { trackedPointer ->
            val distanceSq = (move.position - trackedPointer.down.position).getDistanceSquared()
            if (trackedPointer.peekLine != null || distanceSq >= peekDistanceSqMin) {
                val newPeekKey = touchKeyboard.findKey(trackedPointer.peekLayerId, move.position.normalized(size))
                trackedPeekPointer.value = trackedPointer.copy(
                    peekKey = newPeekKey,
                    peekLine = PeekLine(trackedPointer.down.position, move.position),
                    peekMustSwitchBack = true,
                )
            }
        }
        trackedOutputPointer.value?.takeIf { it.id == move.id }?.let { trackedPointer ->
            val longPress = trackedPointer.longPress
            if (longPress.shouldShowExtendedPopup()) {
                pendingGlidePoints.clear()
                val position = move.position.normalized(size).let { position ->
                    Offset(
                        x = (position.x)
                            .fastCoerceIn(longPress.extendedBounds.left, longPress.extendedBounds.right),
                        y = (position.y - longPress.anchorBounds.height)
                            .fastCoerceIn(longPress.extendedBounds.top, longPress.extendedBounds.bottom - 0.01f),
                    )
                }
                val newFocusedIndex = longPress.getNearestKeyIndex(position)
                if (newFocusedIndex != longPress.extendedFocusedIndex) {
                    trackedOutputPointer.value = trackedPointer.copy(
                        longPress = longPress.copy(extendedFocusedIndex = newFocusedIndex),
                    )
                }
            } else if (spaceBarCursorEnabled && isSpaceBarKey(trackedPointer.downKey)) {
                val dx = move.position.x - trackedPointer.down.position.x
                val dy = move.position.y - trackedPointer.down.position.y
                val downNorm = trackedPointer.down.position.normalized(size)
                val moveNorm = move.position.normalized(size)
                if (shouldActivateSpaceBarScrub(
                        downNormX = downNorm.x,
                        downNormY = downNorm.y,
                        moveNormY = moveNorm.y,
                        keyBounds = trackedPointer.downKey.bounds,
                        dxPx = dx,
                        dyPx = dy,
                        deadzonePx = spaceBarScrubDeadzonePx,
                    )
                ) {
                    val moveRight = dx > 0f
                    val allowed = if (moveRight) spaceBarCursorRightEnabled else spaceBarCursorLeftEnabled
                    if (allowed) {
                        trackedPointer.longPress.extendedJob?.cancel()
                        trackedPointer.repeatJob?.cancel()
                        cancelMultiTap()
                        trackedOutputPointer.value = null
                        val stepDelta = if (moveRight) 1 else -1
                        imeController.updateState {
                            moveCursorHorizontally(stepDelta)
                        }
                        interactionController.performFeedback(InteractionKind.KeyRepeat)
                        trackedSpaceBarCursorPointer.value = TrackedPointer.SpaceBarCursor(
                            id = move.id,
                            down = trackedPointer.down,
                            downKey = trackedPointer.downKey,
                            lastAnchorX = move.position.x,
                        )
                    }
                }
            } else if (pendingGlidePoints.isNotEmpty() && size.width > 0) {
                move.historical.fastForEach { hist ->
                    pendingGlidePoints.add(GlidePoint(hist.position, nowMs))
                }
                pendingGlidePoints.add(GlidePoint(move.position, nowMs))

                val downPos = trackedPointer.down.position
                val distPx = (move.position - downPos).getDistance()
                val keyWidthPx = (trackedPointer.downKey.bounds.width * size.width).coerceAtLeast(1f)
                val elapsedMs = (move.uptimeMillis - trackedPointer.down.uptimeMillis).coerceAtLeast(1L)
                val velocityPxPerMs = distPx / elapsedMs

                if (distPx > keyWidthPx * glideTriggerKeyWidthFactor &&
                    (elapsedMs <= GLIDE_MAX_DETECT_TIME_MS || velocityPxPerMs >= GLIDE_MIN_VELOCITY_PX_PER_MS)
                ) {
                    // Transition from Output tap to Glide gesture
                    trackedPointer.longPress.extendedJob?.cancel()
                    trackedPointer.repeatJob?.cancel()
                    cancelMultiTap()
                    trackedOutputPointer.value = null
                    fadingGlidePoints.value = emptyList()

                    val initialPoints = pendingGlidePoints.toList()
                    pendingGlidePoints.clear()
                    initialPoints.fastForEach { pt ->
                        glideTypingManager.onGlideAddPoint(
                            GlideTypingGesture.Detector.Position(pt.position.x, pt.position.y)
                        )
                    }
                    trackedGlidePointer.value = TrackedPointer.Glide(
                        id = move.id,
                        down = trackedPointer.down,
                        downKey = trackedPointer.downKey,
                        points = initialPoints,
                    )
                } else if (elapsedMs > GLIDE_MAX_DETECT_TIME_MS && distPx < keyWidthPx * 0.5f) {
                    pendingGlidePoints.clear()
                }
            }
        }
    }

    context(scope: CoroutineScope)
    suspend fun handleUp(up: PointerInputChange, size: IntSize) {
        pendingGlidePoints.clear()
        trackedSpaceBarCursorPointer.value?.takeIf { it.id == up.id }?.let {
            trackedSpaceBarCursorPointer.value = null
            return
        }
        trackedGlidePointer.value?.takeIf { it.id == up.id }?.let { trackedGlide ->
            val nowMs = System.currentTimeMillis()
            val finalPoints = trackedGlide.points + GlidePoint(up.position, nowMs)
            glideTypingManager.onGlideAddFinalPoint(
                GlideTypingGesture.Detector.Position(up.position.x, up.position.y)
            )
            glideTypingManager.onGlideComplete(
                GlideTypingGesture.Detector.PointerData(
                    positions = mutableListOf(),
                    startTime = trackedGlide.down.uptimeMillis,
                    isActuallyGesture = true,
                )
            )
            fadingGlidePoints.value = finalPoints
            trackedGlidePointer.value = null
            return
        }
        trackedPeekPointer.value?.takeIf { it.id == up.id }?.let { trackedPointer ->
            imeController.updateState {
                trackedPointer.peekKey?.attrs?.output?.let { emit(it) }
                if (trackedPointer.peekMustSwitchBack) {
                    if (trackedPointer.downKey.isShiftKey) {
                        revertCycleInputShiftState(
                            trackedPointer.downLayerId, trackedPointer.downInputShiftState
                        )
                    } else {
                        switchTouchLayer(trackedPointer.downLayerId)
                    }
                }
            }
            trackedPeekPointer.value = null
            lastUpKeyState = LastUpKey(trackedPointer.downKey, up.uptimeMillis)
        }
        trackedOutputPointer.value?.takeIf { it.id == up.id }?.let { trackedPointer ->
            trackedPointer.longPress.extendedJob?.cancel()
            trackedPointer.repeatJob?.cancel()
            imeController.updateState {
                val output = when {
                    trackedPointer.downKey == trackedMultiTapSeq.value?.touchKey -> null
                    trackedPointer.longPress.shouldShowExtendedPopup() -> {
                        trackedPointer.longPress.extendedKeys.getOrNull(trackedPointer.longPress.extendedFocusedIndex)
                            ?.data?.output
                    }
                    else -> trackedPointer.downKey.attrs.output
                }
                output?.let { emit(it) }
            }
            trackedPeekPointer.update { it?.copy(peekMustSwitchBack = true) }
            trackedOutputPointer.value = null
            lastUpKeyState = LastUpKey(trackedPointer.downKey, up.uptimeMillis)
        }
        trackedMultiTapSeq.update { multiTapSeq ->
            if (multiTapSeq != null) {
                multiTapSeq.commitJob?.cancel() // should never happen, but still ensure we never have 2 active jobs
                multiTapSeq.copy(
                    commitJob = scope.launch {
                        val timingOptions = interactionController.activeTimingOptions.value
                        delay(timingOptions.multiTapTimeout)
                        mutateLocked {
                            if (trackedOutputPointer.value?.longPress?.extendedBounds?.isEmpty == false) {
                                return@mutateLocked
                            }
                            multiTapSeq.commit()
                        }
                    }
                )
            } else null
        }
    }

    suspend fun cancelNonPresent(changes: List<PointerInputChange>) {
        trackedSpaceBarCursorPointer.value?.id?.let { id ->
            if (changes.fastAll { it.id != id }) {
                trackedSpaceBarCursorPointer.value = null
            }
        }
        trackedGlidePointer.value?.id?.let { id ->
            if (changes.fastAll { it.id != id }) {
                cancelGlide()
            }
        }
        trackedPeekPointer.value?.id?.let { id ->
            if (changes.fastAll { it.id != id }) {
                cancelPeek()
            }
        }
        trackedOutputPointer.value?.id?.let { id ->
            if (changes.fastAll { it.id != id }) {
                cancelOutput()
            }
        }
    }

    suspend fun cancelAll() {
        trackedSpaceBarCursorPointer.value = null
        cancelGlide()
        cancelPeek()
        cancelOutput()
    }

    private fun cancelGlide() {
        pendingGlidePoints.clear()
        val trackedGlide = trackedGlidePointer.getAndUpdate { null } ?: return
        fadingGlidePoints.value = trackedGlide.points
        glideTypingManager.onGlideCancelled()
    }

    private suspend fun cancelPeek() {
        val trackedPointer = trackedPeekPointer.getAndUpdate { null } ?: return
        imeController.updateState {
            if (trackedPointer.downKey.isShiftKey) {
                revertCycleInputShiftState(
                    trackedPointer.downLayerId, trackedPointer.downInputShiftState
                )
            } else {
                switchTouchLayer(trackedPointer.downLayerId)
            }
        }
    }

    private suspend fun cancelOutput() {
        pendingGlidePoints.clear()
        cancelMultiTap()
        val trackedPointer = trackedOutputPointer.getAndUpdate { null } ?: return
        trackedPointer.longPress.extendedJob?.cancel()
        trackedPointer.repeatJob?.cancel()
    }

    private suspend fun cancelMultiTap() {
        val multiTapSeq = trackedMultiTapSeq.getAndUpdate { null } ?: return
        multiTapSeq.commitJob?.cancel()
    }

    private fun Offset.normalized(size: IntSize): Offset {
        return Offset(x / size.width, y / size.height)
    }

    private fun extractTrailingLetters(textBefore: String): String {
        if (textBefore.isEmpty()) return ""
        var start = textBefore.length
        while (start > 0 && textBefore[start - 1].isLetter()) {
            start--
        }
        return if (start < textBefore.length) textBefore.substring(start) else ""
    }

    context(scope: CoroutineScope)
    private fun launchExtendedLongPressJob(
        longPressTimeout: Duration,
    ): Job = scope.launch(Dispatchers.Default) {
        delay(longPressTimeout)
        mutateLocked {
            pendingGlidePoints.clear()
            trackedMultiTapSeq.value?.let { multiTapSeq ->
                multiTapSeq.commitJob?.cancel()
                trackedMultiTapSeq.value = null
            }
            val trackedPointer = trackedOutputPointer.value ?: return@mutateLocked
            val longPress = trackedPointer.longPress
            val anchorBounds = longPress.anchorBounds
            val extendedKeys = layoutExtendedLongPressKeys(longPress.extendedKeys, anchorBounds)
            val extendedBounds = anchorBounds.copy(
                left = extendedKeys.fastFold(anchorBounds.left) { acc, key -> minOf(acc, key.bounds.left) },
                top = extendedKeys.fastFold(anchorBounds.top) { acc, key -> minOf(acc, key.bounds.top) },
                right = extendedKeys.fastFold(anchorBounds.right) { acc, key -> maxOf(acc, key.bounds.right) },
                bottom = extendedKeys.fastFold(anchorBounds.bottom) { acc, key -> maxOf(acc, key.bounds.bottom) },
            )
            trackedOutputPointer.value = trackedPointer.copy(
                longPress = trackedPointer.longPress.copy(
                    simpleIndicateExtended = false,
                    extendedBounds = extendedBounds,
                    extendedKeys = extendedKeys,
                ),
            )
        }
    }
}

@Composable
fun rememberPointerTracker(
    touchKeyboard: TouchKeyboard,
): PointerTracker {
    val prefs by FlorisPreferenceStore
    val context = LocalContext.current
    val density = LocalDensity.current
    val imeController = LocalImeController.current
    val interactionController = LocalInteractionController.current
    val glideTypingManager by context.glideTypingManager()
    val nlpManager by context.nlpManager()
    val subtypeManager by context.subtypeManager()

    val glideEnabled by prefs.glide.enabled.collectAsState()
    val glideTriggerPercent by prefs.glide.triggerKeyWidthPercent.collectAsState()
    val adaptiveHitboxesEnabled by prefs.typing.adaptiveHitboxesEnabled.collectAsState()
    val showSimplePopups by prefs.keyboard.popupEnabled.collectAsState()
    val spaceBarSwipeLeft by prefs.gestures.spaceBarSwipeLeft.collectAsState()
    val spaceBarSwipeRight by prefs.gestures.spaceBarSwipeRight.collectAsState()
    val spaceBarScrubStepDp by prefs.gestures.spaceBarScrubStepDp.collectAsState()
    val spaceBarScrubDeadzoneDp by prefs.gestures.spaceBarScrubDeadzoneDp.collectAsState()
    val spaceBarCursorLeftEnabled = spaceBarSwipeLeft == SwipeAction.MOVE_CURSOR_LEFT
    val spaceBarCursorRightEnabled = spaceBarSwipeRight == SwipeAction.MOVE_CURSOR_RIGHT
    // TODO make configurable
    val peekDistanceSqMin = with(density) { 30.dp.toPx().pow(2) }
    val spaceBarScrubDeadzonePx = with(density) { spaceBarScrubDeadzoneDp.coerceIn(8, 32).dp.toPx() }
    val spaceBarScrubStepPx = with(density) { spaceBarScrubStepDp.coerceIn(6, 24).dp.toPx() }
    val glideTriggerKeyWidthFactor = glideTriggerPercent.coerceIn(40, 120) / 100f

    val pointerTracker = remember(
        touchKeyboard,
        glideEnabled,
        glideTriggerKeyWidthFactor,
        adaptiveHitboxesEnabled,
        showSimplePopups,
        spaceBarCursorLeftEnabled,
        spaceBarCursorRightEnabled,
        spaceBarScrubDeadzonePx,
        spaceBarScrubStepPx,
    ) {
        PointerTracker(
            touchKeyboard = touchKeyboard,
            imeController = imeController,
            interactionController = interactionController,
            glideTypingManager = glideTypingManager,
            glideEnabled = glideEnabled,
            showSimplePopups = showSimplePopups,
            peekDistanceSqMin = peekDistanceSqMin,
            spaceBarCursorLeftEnabled = spaceBarCursorLeftEnabled,
            spaceBarCursorRightEnabled = spaceBarCursorRightEnabled,
            spaceBarScrubDeadzonePx = spaceBarScrubDeadzonePx,
            spaceBarScrubStepPx = spaceBarScrubStepPx,
            glideTriggerKeyWidthFactor = glideTriggerKeyWidthFactor,
            adaptiveHitboxesEnabled = adaptiveHitboxesEnabled,
            nextLetterWeightsProvider = { prefix ->
                nlpManager.getNextLetterWeightsSync(subtypeManager.activeSubtype, prefix)
            },
        )
    }

    return pointerTracker
}

fun Modifier.trackPointerInput(
    pointerTracker: PointerTracker,
    model: K3Model,
) = this.pointerInput(pointerTracker, model) {
    try {
        coroutineScope {
            val scope = this
            awaitPointerEventScope {
                while (true) {
                    val event = awaitPointerEvent()
                    val sizeAtEvent = size
                    scope.launch {
                        pointerTracker.mutateLocked {
                            cancelNonPresent(event.changes)
                        }
                    }
                    event.changes.fastForEach { change ->
                        if (change.changedToDown()) {
                            scope.launch {
                                pointerTracker.mutateLocked {
                                    handleDown(change, sizeAtEvent)
                                }
                            }
                        } else if (change.changedToUp()) {
                            scope.launch {
                                pointerTracker.mutateLocked {
                                    handleUp(change, sizeAtEvent)
                                }
                            }
                        } else if (!change.isConsumed) {
                            scope.launch {
                                pointerTracker.mutateLocked {
                                    handleMove(change, sizeAtEvent)
                                }
                            }
                        }
                        change.consume()
                    }
                }
            }
        }
    } finally {
        withContext(NonCancellable) {
            pointerTracker.mutateLocked {
                cancelAll()
            }
        }
    }
}
