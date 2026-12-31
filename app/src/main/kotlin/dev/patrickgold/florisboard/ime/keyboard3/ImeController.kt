/*
 * Copyright (C) 2026 The FlorisBoard Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
import dev.patrickgold.florisboard.ime.text.key.KeyCode
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package dev.patrickgold.florisboard.ime.keyboard3

import android.icu.text.BreakIterator
import android.text.InputType
import android.text.TextUtils
import android.view.KeyEvent
import android.view.inputmethod.InputConnection
import androidx.compose.runtime.staticCompositionLocalOf
import dev.patrickgold.florisboard.FlorisApplication
import dev.patrickgold.florisboard.FlorisImeService
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.ImeUiMode
import dev.patrickgold.florisboard.ime.clipboard.ClipboardManager
import dev.patrickgold.florisboard.ime.clipboard.provider.ClipboardItem
import dev.patrickgold.florisboard.ime.clipboard.provider.ItemType
import dev.patrickgold.florisboard.ime.core.SubtypeManager
import dev.patrickgold.florisboard.ime.editor.FlorisEditorInfo
import dev.patrickgold.florisboard.ime.editor.ImeOptions
import dev.patrickgold.florisboard.ime.editor.InputAttributes
import dev.patrickgold.florisboard.ime.io.StorageController
import dev.patrickgold.florisboard.ime.keyboard.IncognitoMode
import dev.patrickgold.florisboard.ime.keyboard3.extension.loadFoundationKeyboard
import dev.patrickgold.florisboard.ime.keyboard3.hint.FlickKeyHintPlacement
import dev.patrickgold.florisboard.ime.keyboard3.hint.LongPressKeyHintPlacement
import dev.patrickgold.florisboard.ime.keyboard3.touch.FnKeyArrangement
import dev.patrickgold.florisboard.ime.keyboard3.touch.InputShiftState
import dev.patrickgold.florisboard.ime.keyboard3.touch.ShiftKeyBehavior
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchModelCache
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchModelOptions
import dev.patrickgold.florisboard.ime.media.emoji.EmojiSuggestionType
import dev.patrickgold.florisboard.ime.nlp.BreakIterators
import dev.patrickgold.florisboard.ime.nlp.AddWordSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.ClipboardSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.EmojiSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.InferenceDiagnostics
import dev.patrickgold.florisboard.ime.nlp.SuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.WordSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.latin.PersonalLanguageModel
import dev.patrickgold.florisboard.ime.text.key.KeyVariation
import dev.patrickgold.florisboard.lib.FlorisLocale
import dev.patrickgold.florisboard.lib.devtools.flogDebug
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.florisboard.lib.kotlin.collectIn
import org.k3lp.lib.text.K3Descriptor
import org.k3lp.lib.text.K3String
import org.k3lp.lib.text.K3StringOrDescriptor
import org.k3lp.lib.text.asK3String
import org.k3lp.model.K3Model
import org.k3lp.model.layer.K3LayerId
import org.k3lp.runtime.K3Content
import org.k3lp.runtime.K3InputMethod
import org.k3lp.runtime.K3SurroundingText
import org.k3lp.runtime.K3TextRange
import java.lang.ref.WeakReference
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.ExperimentalAtomicApi

/**
 * Provides the [ImeController] instance this composition tree is associated with.
 */
val LocalImeController = staticCompositionLocalOf<ImeController> {
    error("No IME controller is associated with this composition tree.")
}

@OptIn(ExperimentalAtomicApi::class)
class ImeController(
    storageController: StorageController,
    val clipboardManager: ClipboardManager, // TODO ClipboardController
    val subtypeManager: SubtypeManager,
    initialState: ImeState = ImeState(),
    val touchModelCache: TouchModelCache = TouchModelCache(),
) : K3InputMethod<ImeState, ImeEditor, ImeController.UpdateImeStateScope>(
    initialState = initialState,
) {
    private val prefs by FlorisPreferenceStore
    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
    private val breakIterators = BreakIterators()
    private val expectedContentQueue = ExpectedContentQueue()
    private var emitInterceptor = AtomicReference<EmitInterceptor?>(null)
    private var lastGestureCommitLength: Int = 0
    private var lastGestureHadLeadingSpace: Boolean = false
    private var lastGestureCommittedWord: String? = null
    private var lastGesturePrevWord: String? = null
    private var lastGesturePrevPrevWord: String? = null

    private fun clearLastGestureCommit() {
        lastGestureCommitLength = 0
        lastGestureHadLeadingSpace = false
        lastGestureCommittedWord = null
        lastGesturePrevWord = null
        lastGesturePrevPrevWord = null
    }
    private val nlpManagerOrNull
        get() = try {
            FlorisApplication.getHack().nlpManager.value
        } catch (_: Throwable) {
            null
        }

    val activeTouchModelOptions = combine<Any, TouchModelOptions>(
        prefs.keyboard.numberRow.asFlow(),
        prefs.keyboard.fnKeyEnabled.asFlow(),
        prefs.keyboard.fnKeyArrangement.asFlow(),
        prefs.keyboard.longPressKeyHintEnabled.asFlow(),
        prefs.keyboard.longPressKeyHintPlacement.asFlow(),
        prefs.keyboard.multiTapHighlightEnabled.asFlow(),
        prefs.keyboard.flickKeyHintEnabled.asFlow(),
        prefs.keyboard.flickKeyHintPlacement.asFlow(),
    ) { values ->
        TouchModelOptions(
            showNumberRow = values[0] as Boolean,
            fnKeyEnabled = values[1] as Boolean,
            fnKeyArrangement = values[2] as FnKeyArrangement,
            longPressKeyHintEnabled = values[3] as Boolean,
            longPressKeyHintPlacement = values[4] as LongPressKeyHintPlacement,
            multiTapHighlightEnabled = values[5] as Boolean,
            flickKeyHintEnabled = values[6] as Boolean,
            flickKeyHintPlacement = values[7] as FlickKeyHintPlacement,
        )
    }.stateIn(scope, SharingStarted.Eagerly, TouchModelOptions.Default)

    // TODO check if we can implement this differently
    val activeSmartbarVisibleDynamicActionsCount = MutableStateFlow(0)

    init {
        combine(
            prefs.devtools.enabled.asFlow(),
            prefs.devtools.showDragAndDropHelpers.asFlow(),
        ) { devtoolsEnabled, showDragAndDropHelpers ->
            devtoolsEnabled && showDragAndDropHelpers
        }.collectIn(scope) { showDragAndDropHelpers ->
            updateState {
                state = state.copy(
                    flags = state.flags
                        .withDebugShowDragAndDropHelpers(showDragAndDropHelpers),
                )
            }
        }

        combine(
            storageController.activeStorage,
            subtypeManager.activeSubtypeFlow,
        ) { storage, subtype ->
            storage to subtype
        }.collectIn(scope) { (storage, subtype) ->
            loadFoundationKeyboard(this@ImeController, storage, subtype.layoutId)
        }
    }

    fun onHardwareKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event == null) {
            return false
        }
        return when (keyCode) {
            // TODO KeyEvent.KEYCODE_SPACE (auto-commit candidate)
            KeyEvent.KEYCODE_DEL -> true
            KeyEvent.KEYCODE_FORWARD_DEL -> true
            // TODO KeyEvent.KEYCODE_SHIFT_LEFT, KeyEvent.KEYCODE_SHIFT_RIGHT
            else -> false
        }
    }

    fun onHardwareKeyUp(keyCode: Int, event: KeyEvent?): Boolean {
        if (event == null) {
            return false
        }
        return when (keyCode) {
            KeyEvent.KEYCODE_DEL -> {
                updateStateBlocking {
                    emitBackspace()
                }
                true
            }
            KeyEvent.KEYCODE_FORWARD_DEL -> {
                updateStateBlocking {
                    emitForwardDelete()
                }
                true
            }
            // TODO KeyEvent.KEYCODE_SHIFT_LEFT, KeyEvent.KEYCODE_SHIFT_RIGHT
            else -> false
        }
    }

    fun setEmitInterceptor(interceptor: EmitInterceptor?) {
        emitInterceptor.store(interceptor)
    }

    fun snapshotState(): ImeState = activeState.value

    /**
     * Adjusts the capitalization of [word] according to the current [InputShiftState] and active subtype locale.
     */
    fun fixCase(word: CharSequence, shiftState: InputShiftState = snapshotState().flags.inputShiftState): String {
        val raw = word.toString()
        if (raw.isEmpty()) return raw
        val locale = subtypeManager.activeSubtype.primaryLocale.base
        return when (shiftState) {
            InputShiftState.CAPS_LOCK -> raw.uppercase(locale)
            InputShiftState.SHIFTED_MANUAL, InputShiftState.SHIFTED_AUTOMATIC -> {
                raw.replaceFirstChar { if (it.isLowerCase()) it.titlecase(locale) else it.toString() }
            }
            InputShiftState.UNSHIFTED -> raw
        }
    }

    private fun shouldInsertLeadingSpace(textBefore: String, word: String): Boolean {
        if (textBefore.isEmpty() || word.isEmpty()) return false
        val lastChar = textBefore.last()
        val firstChar = word.first()
        if (!firstChar.isLetterOrDigit()) return false
        // Do not insert space after whitespace, opening brackets/quotes, or apostrophes (e.g. French l', c', d', j')
        if (lastChar.isWhitespace() || lastChar in "'’([{«“\"¿¡-/") return false
        return lastChar.isLetterOrDigit() || lastChar in ".,!?;:)»”]"
    }

    // TODO evaluate if we can move to a clean coroutine-based approach in FlorisBoard
    //  for now this helper can be used to update the state from non-suspending contexts
    inline fun updateStateBlocking(crossinline function: UpdateImeStateScope.() -> Unit) {
        runBlocking {
            updateState(function)
        }
    }

    override fun updateStateScopeOf(state: ImeState): UpdateImeStateScope {
        return UpdateImeStateScope(state)
    }

    inner class UpdateImeStateScope(
        state: ImeState,
    ) : UpdateStateScope<ImeState, ImeEditor>(state) {
        fun handleStartInputView(
            ic: WeakReference<InputConnection>,
            info: FlorisEditorInfo,
        ) {
            val newTouchLayerId: K3LayerId
            val keyVariation: KeyVariation
            when (info.inputAttributes.type) {
                InputAttributes.Type.NUMBER -> {
                    keyVariation = KeyVariation.NORMAL
                    newTouchLayerId = ImeLayerIds.Numpad
                }
                InputAttributes.Type.PHONE -> {
                    keyVariation = KeyVariation.NORMAL
                    newTouchLayerId = ImeLayerIds.Telpad
                }
                InputAttributes.Type.TEXT -> {
                    keyVariation = when (info.inputAttributes.variation) {
                        InputAttributes.Variation.EMAIL_ADDRESS,
                        InputAttributes.Variation.WEB_EMAIL_ADDRESS,
                            -> {
                            KeyVariation.EMAIL_ADDRESS
                        }
                        InputAttributes.Variation.PASSWORD,
                        InputAttributes.Variation.VISIBLE_PASSWORD,
                        InputAttributes.Variation.WEB_PASSWORD,
                            -> {
                            KeyVariation.PASSWORD
                        }
                        InputAttributes.Variation.URI -> {
                            KeyVariation.URI
                        }
                        else -> {
                            KeyVariation.NORMAL
                        }
                    }
                    newTouchLayerId = ImeLayerIds.Base
                }
                else -> {
                    keyVariation = KeyVariation.NORMAL
                    newTouchLayerId = ImeLayerIds.Base
                }
            }
            val initialSelection = info.initialSelection
            val initialSurrounding = K3SurroundingText(
                textBefore = info.getInitialTextBeforeCursor(20)?.toString() ?: "",
                textSelected = info.getInitialSelectedText()?.toString() ?: "",
                textAfter = info.getInitialTextAfterCursor(20)?.toString() ?: "",
            )

            val rememberCapsLockState = prefs.typing.rememberCapsLockState.get() &&
                state.flags.inputShiftState == InputShiftState.CAPS_LOCK

            state = state.copy(
                editor = ImeEditor(ic, info),
                touchLayerId = when {
                    rememberCapsLockState && newTouchLayerId.isTextLayer() -> ImeLayerIds.Caps
                    else -> newTouchLayerId
                },
                flags = state.flags
                    .withKeyVariation(keyVariation)
                    .withImeUiMode(
                        if (state.flags.imeUiMode != ImeUiMode.CLIPBOARD || prefs.clipboard.historyHideOnNextTextField.get()) {
                            ImeUiMode.TEXT
                        } else {
                            state.flags.imeUiMode
                        }
                    )
                    .withActionsOverflowVisible(false)
                    .withActionsEditorVisible(false)
                    .withInputShiftState(
                        when {
                            rememberCapsLockState -> InputShiftState.CAPS_LOCK
                            else -> InputShiftState.UNSHIFTED
                        }
                    )
                    .withComposingEnabled(
                        when (newTouchLayerId) {
                            ImeLayerIds.Numpad, ImeLayerIds.Telpad -> false
                            else -> keyVariation != KeyVariation.PASSWORD &&
                                // TODO review if this is the correct approach for composing region support detection
                                //  important: for codemirror6 in browsers, it is important that composing is disabled,
                                //  else all sorts of weird behavior starts to occur
                                info.isRichInputEditor &&
                                info.inputAttributes.flagTextAutoCorrect
                        }
                    )
                    .withIncognitoMode(
                        when (prefs.suggestion.incognitoMode.get()) {
                            IncognitoMode.FORCE_OFF -> false
                            IncognitoMode.FORCE_ON -> true
                            IncognitoMode.DYNAMIC_ON_OFF -> {
                                info.imeOptions.flagNoPersonalizedLearning ||
                                    prefs.suggestion.forceIncognitoModeFromDynamic.get()
                            }
                        }
                    )
            )
            resetContent(initialSelection, initialSurrounding)
            expectedContentQueue.clear()
            clearLastGestureCommit()
            refreshNlpSuggestions()
        }

        private fun isLearningAllowed(): Boolean {
            if (!prefs.suggestion.personalLearningEnabled.get()) return false
            if (state.flags.isIncognitoMode) return false
            if (state.editor.info.isRawInputEditor) return false
            if (state.editor.info.imeOptions.flagNoPersonalizedLearning) return false
            return state.flags.keyVariation == KeyVariation.NORMAL
        }

        fun handleUpdateSelection(newSelection: K3TextRange) {
            val content = expectedContentQueue.popUntilOrNull { it.selection == newSelection }
            if (content != null) {
                flogDebug { "DEDUPLICATED!!1" }
                return
            }
            clearLastGestureCommit()
            resetContent(newSelection, state.editor.getSurroundingText(50, 10))
            expectedContentQueue.push(state.content)
            refreshNlpSuggestions()
        }

        override fun emit(value: K3StringOrDescriptor) {
            val interceptor = emitInterceptor.load()
            if (interceptor != null) {
                interceptor.onEmit(value)
                return
            }
            super.emit(value)
        }

        override fun emitText(value: K3String) {
            val hadRecentGestureCommit = lastGestureCommitLength > 0
            clearLastGestureCommit()

            val rawText = value.toText()
            val textBefore = state.content.surroundingText.textBefore
            val isUriField = state.flags.keyVariation == KeyVariation.URI
            val autoCapIEnabled = prefs.typing.autoCapitalizeStandaloneI.get() &&
                (!isUriField || prefs.typing.autoCapitalizeStandaloneIInUri.get())
            val autoCapStandaloneI = autoCapIEnabled &&
                !hadRecentGestureCommit &&
                !state.editor.info.isRawInputEditor &&
                (state.flags.keyVariation == KeyVariation.NORMAL || isUriField) &&
                state.content.selection.isCollapsed() &&
                subtypeManager.activeSubtype.primaryLocale.language.equals("en", ignoreCase = true) &&
                shouldAutoCapitalizeStandaloneI(textBefore, rawText, isUriField = isUriField)

            if (
                !hadRecentGestureCommit &&
                isLearningAllowed() &&
                state.content.selection.isCollapsed() &&
                rawText.isNotEmpty() &&
                (rawText[0].isWhitespace() || rawText[0] in ".,!?;:)")
            ) {
                PersonalLanguageModel.extractCompletedWordAndContext(textBefore)
                    ?.let { (prevPrevWord, prevWord, completedWord) ->
                        val finalWord = if (autoCapStandaloneI) "I" else completedWord
                        InferenceDiagnostics.recordManualWordCommitted(finalWord)
                        nlpManagerOrNull?.recordWordCommitted(
                            subtype = subtypeManager.activeSubtype,
                            word = finalWord,
                            previousWord = prevWord,
                            weight = 1.0f,
                            isPrivateSession = false,
                            prevPrevWord = prevPrevWord,
                        )
                    }
            }

            if (autoCapStandaloneI) {
                replaceCharactersBeforeCursor(1, "I$rawText")
                refreshNlpSuggestions()
                return
            }

            val effectiveValue = if (
                hadRecentGestureCommit &&
                !state.editor.info.isRawInputEditor &&
                state.content.selection.isCollapsed() &&
                shouldInsertLeadingSpace(textBefore, rawText)
            ) {
                " $rawText".asK3String()
            } else {
                value
            }

            super.emitText(effectiveValue)
            expectedContentQueue.push(state.content)
            reevaluateInputShiftState()
            refreshNlpSuggestions()
        }

        override fun emitDescriptor(descriptor: K3Descriptor) {
            val windowController = FlorisImeService.windowControllerOrNull()
            when (descriptor) {
                // TODO once k3lp supports this remove
                ImeActions.Delete -> emitForwardDelete()
                ImeActions.ArrowDown -> state.editor.sendDownUpKeyEvent(KeyEvent.KEYCODE_DPAD_DOWN)
                ImeActions.ArrowLeft -> moveCursorHorizontally(-1)
                ImeActions.ArrowRight -> moveCursorHorizontally(1)
                ImeActions.ArrowUp -> state.editor.sendDownUpKeyEvent(KeyEvent.KEYCODE_DPAD_UP)
                // TODO clipboard manager needs a rewrite to match the new state paradigm
                ImeActions.ClipboardCopy -> {
                    if (state.editor.info.isRichInputEditor) {
                        val text = state.content.surroundingText.textSelected
                        if (text.isNotEmpty()) {
                            clipboardManager.addNewPlaintext(text)
                        }
                    } else {
                        state.editor.performClipboardCopy()
                    }
                }
                ImeActions.ClipboardCut -> {
                    if (state.editor.info.isRichInputEditor) {
                        val text = state.content.surroundingText.textSelected
                        if (text.isNotEmpty()) {
                            clipboardManager.addNewPlaintext(text)
                            emitBackspace()
                        }
                    } else {
                        state.editor.performClipboardCut()
                    }
                }
                ImeActions.ClipboardPaste -> {
                    if (state.editor.info.isRichInputEditor) {
                        emitClipboardItem(clipboardManager.primaryClip)
                    } else {
                        state.editor.performClipboardPaste()
                    }
                }
                ImeActions.ClipboardClearHistory -> clipboardManager.clearHistory()
                ImeActions.ClipboardClearFullHistory -> clipboardManager.clearFullHistory()
                ImeActions.ClipboardClearPrimaryClip -> {
                    if (prefs.clipboard.clearPrimaryClipAffectsHistoryIfUnpinned.get()) {
                        clipboardManager.primaryClip?.let { clipboardManager.deleteClip(it, onlyIfUnpinned = true) }
                    }
                    clipboardManager.updatePrimaryClip(null)
                    // TODO we have no ref here:
                    //  appContext.showShortToastSync(R.string.clipboard__cleared_primary_clip)
                }
                ImeActions.SelectAll -> state.editor.performSelectAll()
                ImeActions.Share -> {
                    val text = state.content.surroundingText.textSelected
                    if (text.isNotEmpty()) {
                        state.editor.performTextShare()
                    }
                }
                ImeActions.ShowImeWindow -> FlorisImeService.showUi()
                ImeActions.HideImeWindow -> FlorisImeService.hideUi()
                ImeActions.ShowTextPanel -> {
                    state = state.copy(
                        flags = state.flags.withImeUiMode(ImeUiMode.TEXT),
                    )
                }
                ImeActions.ShowMediaPanel -> {
                    state = state.copy(
                        flags = state.flags.withImeUiMode(ImeUiMode.MEDIA),
                    )
                }
                ImeActions.ShowClipboardPanel -> {
                    state = state.copy(
                        flags = state.flags.withImeUiMode(ImeUiMode.CLIPBOARD),
                    )
                }
                ImeActions.Undo -> state.editor.performUndo()
                ImeActions.Redo -> state.editor.performRedo()
                ImeActions.Settings -> FlorisImeService.launchSettings()
                ImeActions.ShowInputMethodPicker -> FlorisImeService.showImePicker()
                ImeActions.SwitchToPrevInputMethod -> FlorisImeService.switchToPrevInputMethod()
                ImeActions.SwitchToNextInputMethod -> FlorisImeService.switchToNextInputMethod()
                ImeActions.ShowSubtypePicker -> {} // TODO
                ImeActions.SwitchToPrevSubtype -> subtypeManager.switchToPrevSubtype()
                ImeActions.SwitchToNextSubtype -> subtypeManager.switchToNextSubtype()
                ImeActions.ToggleActionsEditor -> {
                    state = state.copy(
                        flags = state.flags
                            .withActionsEditorVisible(!state.flags.isActionsEditorVisible),
                    )
                }
                ImeActions.ToggleActionsOverflow -> {
                    state = state.copy(
                        flags = state.flags
                            .withActionsOverflowVisible(!state.flags.isActionsOverflowVisible),
                    )
                }
                ImeActions.ToggleCompactLayout -> windowController?.actions?.toggleCompactLayout()
                ImeActions.ToggleFloatingWindow -> windowController?.actions?.toggleFloatingWindow()
                ImeActions.ToggleResizeMode -> windowController?.editor?.toggleEnabled()
                ImeActions.CompactLayoutToLeft -> windowController?.actions?.compactLayoutToLeft()
                ImeActions.CompactLayoutToRight -> windowController?.actions?.compactLayoutToRight()
                ImeActions.ExternalVoiceInput -> FlorisImeService.switchToVoiceInputMethod()
                else -> super.emitDescriptor(descriptor)
            }
            reevaluateInputShiftState()
        }

        fun moveCursorHorizontally(deltaSteps: Int) {
            if (deltaSteps == 0) return
            clearLastGestureCommit()
            val newPos = state.editor.moveCursorHorizontally(deltaSteps, state.content.selection)
            if (newPos != null) {
                state = state.copy(
                    content = state.content.copy(
                        selection = K3TextRange(newPos, newPos),
                    ),
                )
            }
            reevaluateInputShiftState()
        }

        override fun emitBackspace() {
            if (lastGestureCommitLength > 0 &&
                prefs.glide.immediateBackspaceDeletesWord.get() &&
                state.content.selection.isCollapsed() &&
                !state.editor.info.isRawInputEditor
            ) {
                // Keep any auto-inserted leading space so manually typing or re-gliding
                // the replacement word stays separated from the preceding word.
                val deleteCount = if (lastGestureHadLeadingSpace) {
                    (lastGestureCommitLength - 1).coerceAtLeast(1)
                } else {
                    lastGestureCommitLength
                }
                val rejectedWord = lastGestureCommittedWord
                val rejectedPrev = lastGesturePrevWord
                val rejectedPrevPrev = lastGesturePrevPrevWord
                clearLastGestureCommit()
                InferenceDiagnostics.recordGlideBackspaceUndo(rejectedWord)
                if (rejectedWord != null && isLearningAllowed()) {
                    nlpManagerOrNull?.undoWordCommitted(
                        subtype = subtypeManager.activeSubtype,
                        word = rejectedWord,
                        previousWord = rejectedPrev,
                        weight = 1.0f,
                        prevPrevWord = rejectedPrevPrev,
                    )
                }
                replaceCharactersBeforeCursor(deleteCount, "")
                refreshNlpSuggestions()
                return
            }
            clearLastGestureCommit()
            super.emitBackspace()
            expectedContentQueue.push(state.content)
            reevaluateInputShiftState()
            refreshNlpSuggestions()
        }

        override fun emitEnter() {
            clearLastGestureCommit()
            val info = state.editor.info
            val isShiftPressed = false // TODO inputEventDispatcher.isPressed(KeyCode.SHIFT)
            if (info.imeOptions.flagNoEnterAction || info.inputAttributes.flagTextMultiLine && isShiftPressed) {
                emitEnterKey()
            } else {
                when (val action = info.imeOptions.action) {
                    ImeOptions.Action.UNSPECIFIED,
                    ImeOptions.Action.DONE,
                    ImeOptions.Action.GO,
                    ImeOptions.Action.NEXT,
                    ImeOptions.Action.PREVIOUS,
                    ImeOptions.Action.SEARCH,
                    ImeOptions.Action.SEND -> emitEnterAction(action)
                    else -> emitEnterKey()
                }
            }
        }

        fun emitEnterKey() {
            val info = state.editor.info
            if (info.isRawInputEditor) {
                state.editor.sendDownUpKeyEvent(KeyEvent.KEYCODE_ENTER)
            } else {
                emitText(NEWLINE_SEQ)
            }
        }

        fun emitEnterAction(action: ImeOptions.Action) {
            state.editor.performEditorAction(action)
        }

        fun emitForwardDelete() {
            clearLastGestureCommit()
            // TODO request additional text if too low on context length
            if (state.content.selection.isNotCollapsed()) {
                emitBackspace()
            } else {
                val newSurroundingText = state.content.surroundingText.copy(
                    textAfter = state.content.surroundingText.textAfter.let { text ->
                        // TODO unicode
                        if (text.isEmpty()) text else text.substring(1)
                    },
                )
                state = state.copy(
                    content = state.content.copy(
                        surroundingText = newSurroundingText,
                    ),
                )
                state.editor.deleteSurroundingText(
                    charsBefore = 0,
                    charsAfter = 1, // TODO
                )
            }
        }

        fun emitCandidate(candidate: SuggestionCandidate) {
            scope.launch {
                candidate.sourceProvider?.notifySuggestionAccepted(subtypeManager.activeSubtype, candidate)
            }
            when (candidate) {
                is ClipboardSuggestionCandidate -> emitClipboardItem(candidate.clipboardItem)
                is AddWordSuggestionCandidate -> {
                    nlpManagerOrNull?.clearSuggestions()
                    try {
                        val ctx = FlorisApplication.getHack()
                        android.os.Handler(android.os.Looper.getMainLooper()).post {
                            android.widget.Toast.makeText(
                                ctx,
                                "Added \"${candidate.word}\" to dictionary",
                                android.widget.Toast.LENGTH_SHORT,
                            ).show()
                        }
                    } catch (_: Throwable) {
                    }
                }
                else -> emitCompletion(candidate)
            }
        }

        fun emitClipboardItem(item: ClipboardItem?): Boolean {
            return item != null && when (item.type) {
                ItemType.TEXT -> {
                    val text = item.text?.asK3String()
                    if (text != null) {
                        emitText(text)
                        true
                    } else {
                        false
                    }
                }
                ItemType.IMAGE, ItemType.VIDEO -> {
                    state.editor.performClipboardPasteMedia(item)
                }
            }.also {
                if (prefs.clipboard.historyHideOnPaste.get()) {
                    state = state.copy(
                        flags = state.flags.withImeUiMode(ImeUiMode.TEXT)
                    )
                }
            }
        }

        /**
         * Commits a word produced by Glide Typing, applying the current shift/caps state
         * and prepending a space if preceded by a word character or closing punctuation.
         */
        fun commitGesture(word: CharSequence): Boolean {
            val rawWord = word.toString()
            if (rawWord.isEmpty() || state.editor.info.isRawInputEditor) return false
            val casedWord = fixCase(rawWord, state.flags.inputShiftState)
            val textBefore = state.content.surroundingText.textBefore
            val (prevPrevWord, rawPrevWord) = PersonalLanguageModel.extractContextWordsForGlide(textBefore)
            val needsLeadingSpace = state.content.selection.isCollapsed() &&
                shouldInsertLeadingSpace(textBefore, casedWord)
            val textToEmit = if (needsLeadingSpace) " $casedWord" else casedWord

            val isUriField = state.flags.keyVariation == KeyVariation.URI
            val autoCapIEnabled = prefs.typing.autoCapitalizeStandaloneI.get() &&
                (!isUriField || prefs.typing.autoCapitalizeStandaloneIInUri.get())
            val autoCapStandaloneI = autoCapIEnabled &&
                needsLeadingSpace &&
                (state.flags.keyVariation == KeyVariation.NORMAL || isUriField) &&
                subtypeManager.activeSubtype.primaryLocale.language.equals("en", ignoreCase = true) &&
                shouldAutoCapitalizeStandaloneI(textBefore, " ", isUriField = isUriField)
            val prevWord = if (autoCapStandaloneI) "I" else rawPrevWord

            if (autoCapStandaloneI) {
                replaceCharactersBeforeCursor(1, "I $casedWord")
            } else {
                super.emitText(textToEmit.asK3String())
                expectedContentQueue.push(state.content)
                reevaluateInputShiftState()
            }
            lastGestureCommitLength = textToEmit.length
            lastGestureHadLeadingSpace = needsLeadingSpace
            lastGestureCommittedWord = rawWord
            lastGesturePrevWord = prevWord
            lastGesturePrevPrevWord = prevPrevWord
            InferenceDiagnostics.recordGlideCommit(rawWord)
            if (isLearningAllowed()) {
                nlpManagerOrNull?.recordWordCommitted(
                    subtype = subtypeManager.activeSubtype,
                    word = rawWord,
                    previousWord = prevWord,
                    weight = 1.0f,
                    isPrivateSession = false,
                    prevPrevWord = prevPrevWord,
                )
            }
            return true
        }

        fun emitCompletion(candidate: SuggestionCandidate): Boolean {
            val text = candidate.text.toString()
            if (text.isEmpty() || state.editor.info.isRawInputEditor) return false

            if (candidate is EmojiSuggestionCandidate) {
                val textBefore = state.content.surroundingText.textBefore
                val colonPrefix = prefs.emoji.suggestionType.get().prefix
                val tokenStart = textBefore.lastIndexOfAny(charArrayOf(' ', '\n', '\t')) + 1
                val activeToken = textBefore.substring(tokenStart)
                if (colonPrefix.isNotEmpty() && activeToken.startsWith(colonPrefix) && state.content.selection.isCollapsed()) {
                    // Explicit :shortcode replacement (e.g. ":fire" -> "🔥")
                    replaceCharactersBeforeCursor(activeToken.length, text)
                } else {
                    // Contextual emoji suggestion: append after the current word without replacing it
                    val needsSpace = textBefore.isNotEmpty() && !textBefore.last().isWhitespace()
                    val emitStr = if (needsSpace) " $text" else text
                    super.emitText(emitStr.asK3String())
                    expectedContentQueue.push(state.content)
                    reevaluateInputShiftState()
                }
                clearLastGestureCommit()
                nlpManagerOrNull?.notifyEmojiSuggestionAccepted(subtypeManager.activeSubtype, candidate)
                nlpManagerOrNull?.clearSuggestions()
                return true
            }

            if (lastGestureCommitLength > 0 && state.content.selection.isCollapsed()) {
                val replacement = if (lastGestureHadLeadingSpace) " $text" else text
                val countToReplace = lastGestureCommitLength
                val wrongWord = lastGestureCommittedWord
                val prevWord = lastGesturePrevWord
                val prevPrevWord = lastGesturePrevPrevWord
                replaceCharactersBeforeCursor(countToReplace, replacement)
                lastGestureCommitLength = replacement.length
                lastGestureCommittedWord = text
                if (wrongWord != null && !wrongWord.equals(text, ignoreCase = true)) {
                    InferenceDiagnostics.recordSmartbarGlideReplacement(wrongWord, text)
                }
                if (isLearningAllowed()) {
                    if (wrongWord != null && !wrongWord.equals(text, ignoreCase = true)) {
                        nlpManagerOrNull?.undoWordCommitted(
                            subtype = subtypeManager.activeSubtype,
                            word = wrongWord,
                            previousWord = prevWord,
                            weight = 1.0f,
                            prevPrevWord = prevPrevWord,
                        )
                    }
                    nlpManagerOrNull?.recordWordCommitted(
                        subtype = subtypeManager.activeSubtype,
                        word = text,
                        previousWord = prevWord,
                        weight = 2.5f,
                        isPrivateSession = false,
                        prevPrevWord = prevPrevWord,
                    )
                }
                nlpManagerOrNull?.clearSuggestions()
                return true
            }

            val (prevPrevWord, prevWord) = PersonalLanguageModel.extractContextWordsBeforeActive(
                state.content.surroundingText.textBefore
            )
            val composition = state.content.composition
            if (composition != null && composition.isNotCollapsed() && state.content.selection.isCollapsed()) {
                val countToReplace = (state.content.selection.min - composition.min).coerceAtLeast(0)
                if (countToReplace > 0) {
                    replaceCharactersBeforeCursor(countToReplace, text)
                    clearLastGestureCommit()
                    if (isLearningAllowed()) {
                        nlpManagerOrNull?.recordWordCommitted(
                            subtype = subtypeManager.activeSubtype,
                            word = text,
                            previousWord = prevWord,
                            weight = 1.5f,
                            isPrivateSession = false,
                            prevPrevWord = prevPrevWord,
                        )
                    }
                    nlpManagerOrNull?.clearSuggestions()
                    return true
                }
            }

            if (state.content.selection.isCollapsed()) {
                val textBefore = state.content.surroundingText.textBefore
                var wordChars = 0
                while (wordChars < textBefore.length) {
                    val ch = textBefore[textBefore.length - 1 - wordChars]
                    if (ch.isLetter() || ch == '\'' || ch == '’') {
                        wordChars++
                    } else {
                        break
                    }
                }
                if (wordChars > 0) {
                    replaceCharactersBeforeCursor(wordChars, text)
                    clearLastGestureCommit()
                    if (isLearningAllowed()) {
                        nlpManagerOrNull?.recordWordCommitted(
                            subtype = subtypeManager.activeSubtype,
                            word = text,
                            previousWord = prevWord,
                            weight = 1.5f,
                            isPrivateSession = false,
                            prevPrevWord = prevPrevWord,
                        )
                    }
                    nlpManagerOrNull?.clearSuggestions()
                    return true
                }
            }

            // Next-word prediction insertion (no active word being replaced)
            val textBefore = state.content.surroundingText.textBefore
            val needsLeadingSpace = state.content.selection.isCollapsed() &&
                shouldInsertLeadingSpace(textBefore, text)
            val trailingSpace = if (candidate is WordSuggestionCandidate && !text.endsWith(" ")) " " else ""
            val textToEmit = (if (needsLeadingSpace) " $text" else text) + trailingSpace
            super.emitText(textToEmit.asK3String())
            expectedContentQueue.push(state.content)
            clearLastGestureCommit()
            InferenceDiagnostics.recordNextWordAccepted()
            if (isLearningAllowed()) {
                nlpManagerOrNull?.recordWordCommitted(
                    subtype = subtypeManager.activeSubtype,
                    word = text,
                    previousWord = prevWord,
                    weight = 1.5f,
                    isPrivateSession = false,
                    prevPrevWord = prevPrevWord,
                )
            }
            reevaluateInputShiftState()
            refreshNlpSuggestions()
            return true
        }

        private fun replaceCharactersBeforeCursor(count: Int, replacement: String) {
            val cursor = state.content.selection.min
            val actualCount = count.coerceIn(0, cursor)
            val replaceStart = cursor - actualCount
            val newCursor = replaceStart + replacement.length
            val newSelection = K3TextRange(newCursor, newCursor)
            val oldBefore = state.content.surroundingText.textBefore
            val dropCount = actualCount.coerceAtMost(oldBefore.length)
            val newBefore = oldBefore.dropLast(dropCount) + replacement
            val newSurrounding = state.content.surroundingText.copy(
                textBefore = newBefore,
                textSelected = "",
            )
            val newComposition = evaluateCompositionOf(state.model, newSelection, newSurrounding)
            state.editor.replaceText(
                range = replaceStart until cursor,
                text = replacement,
                newSelection = newSelection,
                newComposition = newComposition,
            )
            resetContent(newSelection, newSurrounding)
            expectedContentQueue.push(state.content)
        }

        private fun refreshNlpSuggestions() {
            val nlp = nlpManagerOrNull ?: return
            if (state.editor.info.isRawInputEditor ||
                state.flags.keyVariation == KeyVariation.PASSWORD ||
                !nlp.isSuggestionOn()
            ) {
                nlp.clearSuggestions()
                return
            }
            nlp.suggest(subtypeManager.activeSubtype, state.content)
        }

        override fun switchTouchLayer(newTouchLayerId: K3LayerId) {
            if (newTouchLayerId.isTextLayer()) {
                super.switchTouchLayer(state.flags.inputShiftState.correspondingLayerId)
            } else {
                super.switchTouchLayer(newTouchLayerId)
            }
        }

        fun cycleInputShiftState(isDoubleTap: Boolean) {
            val shiftKeyBehavior = prefs.typing.shiftKeyBehavior.get()
            val oldInputShiftState = state.flags.inputShiftState
            val newInputShiftState = when (shiftKeyBehavior) {
                ShiftKeyBehavior.CAPSLOCK_BY_DOUBLE_TAP -> when {
                    isDoubleTap -> InputShiftState.CAPS_LOCK
                    oldInputShiftState == InputShiftState.UNSHIFTED -> InputShiftState.SHIFTED_MANUAL
                    else -> InputShiftState.UNSHIFTED
                }
                ShiftKeyBehavior.CAPSLOCK_BY_CYCLE -> when (oldInputShiftState) {
                    InputShiftState.UNSHIFTED -> InputShiftState.SHIFTED_MANUAL
                    InputShiftState.SHIFTED_MANUAL -> InputShiftState.CAPS_LOCK
                    InputShiftState.SHIFTED_AUTOMATIC -> InputShiftState.UNSHIFTED
                    InputShiftState.CAPS_LOCK -> InputShiftState.UNSHIFTED
                }
            }
            state = state.copy(
                touchLayerId = newInputShiftState.correspondingLayerId,
                flags = state.flags.withInputShiftState(newInputShiftState),
            )
        }

        fun revertCycleInputShiftState(
            newTouchLayerId: K3LayerId,
            newInputShiftState: InputShiftState,
        ) {
            state = state.copy(
                touchLayerId = newTouchLayerId,
                flags = state.flags.withInputShiftState(newInputShiftState),
            )
        }

        fun reevaluateInputShiftState() {
            val isPeekOngoing = false // TODO
            if (state.flags.inputShiftState == InputShiftState.CAPS_LOCK || isPeekOngoing) return
            val capsMode = state.content.cursorCapsMode(state.editor.info.inputAttributes)
            val shift = prefs.typing.autoCapitalization.get()
                && capsMode != InputAttributes.CapsMode.NONE
                // && subtypeManager.activeSubtype.primaryLocale.supportsCapitalization
            val inputShiftState = when {
                shift -> InputShiftState.SHIFTED_AUTOMATIC
                else -> InputShiftState.UNSHIFTED
            }
            val touchLayerId = when {
                state.touchLayerId.isTextLayer() -> inputShiftState.correspondingLayerId
                else -> state.touchLayerId
            }
            state = state.copy(
                touchLayerId = touchLayerId,
                flags = state.flags.withInputShiftState(inputShiftState),
            )
        }

        override fun resetContent(newSelection: K3TextRange, newSurrounding: K3SurroundingText) {
            super.resetContent(newSelection, newSurrounding)
            reevaluateInputShiftState()
        }

        override fun resetContent() {
            super.resetContent()
            reevaluateInputShiftState()
        }

        fun handleFinishInputView() {
            resetContent()
            state = state.copy(editor = ImeEditor.Disconnected)
            expectedContentQueue.clear()
        }

        override fun evaluateCompositionOf(
            model: K3Model,
            selection: K3TextRange,
            surroundingText: K3SurroundingText
        ): K3TextRange? {
            if (selection.isNotCollapsed() || !state.flags.isComposingEnabled) {
                return null
            }
            // TODO rework how we get the primary locale
            val locale = FlorisLocale.fromTag(model.locales.getOrElse(0) { "" })
            return breakIterators.word(locale) {
                it.setText(surroundingText.textBefore)
                val end = it.last()
                val isWord = it.ruleStatus != BreakIterator.WORD_NONE
                if (isWord) {
                    val start = it.previous().let { pos ->
                        // Include Emoji indicator in local composing. This is required so that emoji suggestion indicator
                        // can be detected in the composing text.
                        (pos - 1).takeIf { updatedPos ->
                            surroundingText.textBefore.getOrNull(updatedPos) == EmojiSuggestionType.LEADING_COLON.prefix.first()
                        } ?: pos
                    }
                    val offset = (selection.min - surroundingText.textBefore.length).coerceAtLeast(0)
                    K3TextRange(start + offset, end + offset)
                } else {
                    null
                }
            }
        }
    }

    companion object {
        private val NEWLINE_SEQ = "\n".asK3String()

        /**
         * Returns true when [textBefore] ends with a standalone lowercase English pronoun `i`
         * and [nextText] begins with whitespace, sentence/closing punctuation, or an apostrophe
         * (e.g., `"i "` -> `"I "`, `"hello i."` -> `"hello I."`, `"i'"` -> `"I'"`).
         *
         * In URI/browser omnibox fields ([isUriField] = true), only triggers when `i` is preceded
         * by start-of-input or whitespace and followed by whitespace or an apostrophe, so URLs
         * (e.g. `site.com/i.html`) are never altered while natural-language search queries still work.
         */
        internal fun shouldAutoCapitalizeStandaloneI(
            textBefore: String,
            nextText: String,
            isUriField: Boolean = false,
        ): Boolean {
            if (textBefore.isEmpty() || nextText.isEmpty()) return false
            if (textBefore.last() != 'i') return false
            val trigger = nextText[0]
            if (isUriField) {
                if (!trigger.isWhitespace() && trigger != '\'' && trigger != '’') return false
                if (textBefore.length >= 2 && !textBefore[textBefore.length - 2].isWhitespace()) return false
                return true
            }
            if (!trigger.isWhitespace() && trigger !in ".,!?;:)'’") return false
            if (textBefore.length >= 2) {
                val prev = textBefore[textBefore.length - 2]
                if (prev.isLetterOrDigit() || prev == '\'' || prev == '’') return false
            }
            return true
        }
    }
}

enum class OperationUnit {
    CHARACTERS,
    WORDS;
}

enum class OperationScope {
    BEFORE_CURSOR,
    AFTER_CURSOR;
}

fun interface EmitInterceptor {
    fun onEmit(value: K3StringOrDescriptor)
}

private class ExpectedContentQueue {
    private val list = mutableListOf<K3Content>()

    fun popUntilOrNull(predicate: (K3Content) -> Boolean): K3Content? {
        while (list.isNotEmpty()) {
            val item = list[0]
            if (predicate(item)) return item
            list.removeAt(0)
        }
        return null
    }

    fun push(item: K3Content) {
        list.add(item)
    }

    fun clear() {
        list.clear()
    }
}

fun K3Content.cursorCapsMode(inputAttributes: InputAttributes): InputAttributes.CapsMode {
    if (selection.min > 0 && surroundingText.textBefore.isEmpty()) {
        return InputAttributes.CapsMode.NONE
    }
    val effectiveFlags = when {
        inputAttributes.capsMode != InputAttributes.CapsMode.NONE -> inputAttributes.raw
        inputAttributes.type == InputAttributes.Type.TEXT && inputAttributes.variation !in setOf(
            InputAttributes.Variation.PASSWORD,
            InputAttributes.Variation.VISIBLE_PASSWORD,
            InputAttributes.Variation.WEB_PASSWORD,
            InputAttributes.Variation.EMAIL_ADDRESS,
            InputAttributes.Variation.WEB_EMAIL_ADDRESS,
            InputAttributes.Variation.URI,
            InputAttributes.Variation.FILTER,
        ) -> inputAttributes.raw or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
        else -> inputAttributes.raw
    }
    return InputAttributes.CapsMode.fromFlags(
        TextUtils.getCapsMode(surroundingText.textBefore, surroundingText.textBefore.length, effectiveFlags)
    )
}
