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

package dev.patrickgold.florisboard.ime.keyboard3

import android.content.ClipDescription
import android.content.ContentUris
import android.content.Intent
import android.os.Build
import android.os.SystemClock
import android.view.KeyCharacterMap
import android.view.KeyEvent
import android.view.inputmethod.InputConnection
import androidx.core.view.inputmethod.InputConnectionCompat
import androidx.core.view.inputmethod.InputContentInfoCompat
import dev.patrickgold.florisboard.FlorisApplication
import dev.patrickgold.florisboard.ime.clipboard.provider.ClipboardFileStorage
import dev.patrickgold.florisboard.ime.clipboard.provider.ClipboardItem
import dev.patrickgold.florisboard.ime.editor.FlorisEditorInfo
import dev.patrickgold.florisboard.ime.editor.ImeOptions
import org.k3lp.runtime.K3Editor
import org.k3lp.runtime.K3SurroundingText
import org.k3lp.runtime.K3TextRange
import java.lang.ref.WeakReference
import java.text.BreakIterator
import kotlin.contracts.InvocationKind
import kotlin.contracts.contract
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

open class ImeEditor(
    val ic: WeakReference<InputConnection>,
    val info: FlorisEditorInfo,
) : K3Editor {
    fun getSurroundingText(charsBefore: Int, charsAfter: Int): K3SurroundingText {
        val ic = ic.get() ?: return K3SurroundingText.Empty
        // TODO maybe use eet for getSurroundingText??
//        val eet = ic.getExtractedText(
//            ExtractedTextRequest().apply {
//                token = -1
//                flags = 0
//                hintMaxLines = 10
//                hintMaxChars = 10000
//            },
//            0,
//        )
//        eet.
        val textBeforeCursor = ic.getTextBeforeCursor(charsBefore, 0) ?: return K3SurroundingText.Empty
        val textAfterCursor = ic.getTextAfterCursor(charsAfter, 0) ?: return K3SurroundingText.Empty
        val textSelected = ic.getSelectedText(0) ?: ""
        //val surroundingText = TextUtils.concat(textBeforeCursor, textSelected, textAfterCursor)
        return K3SurroundingText(
            textBefore = textBeforeCursor.toString(),
            textSelected = textSelected.toString(),
            textAfter = textAfterCursor.toString(),
        )
    }

    // TODO this function is very heavy => we need to optimize k3lp to provide:
    //  insertAtSelection() (for simple appends)
    //  deleteAroundSelection() for bksp/fw delete
    //  in some cases replaceText() is needed due to the transform rules, but we abuse it waaaay too much
    override fun replaceText(
        range: IntRange,
        text: String,
        newSelection: K3TextRange,
        newComposition: K3TextRange?,
    ) {
        val ic = ic.get() ?: return
        ic.beginBatchEdit()
        ic.setComposingRegion(range.first, range.last + 1)
        ic.commitText(text, 1)
        ic.setSelection(newSelection.start, newSelection.end)
        setComposition(newComposition)
        ic.endBatchEdit()
    }

    fun deleteSurroundingText(charsBefore: Int, charsAfter: Int) {
        val ic = ic.get() ?: return
        ic.deleteSurroundingText(charsBefore, charsAfter)
    }

    /**
     * Moves the text cursor horizontally by [deltaSteps] grapheme clusters (negative = left,
     * positive = right).
     *
     * For normal text fields this uses [InputConnection.setSelection] directly instead of sending
     * `KEYCODE_DPAD_LEFT`/`RIGHT` key events, preventing unhandled D-pad events from bubbling up
     * to host app containers (such as Reddit's ViewPager/HorizontalPager post-swipe gesture) or
     * shifting focus out of the editor. Raw terminal editors still receive D-pad key events.
     *
     * @return the new absolute cursor index if [InputConnection.setSelection] was used, or `null`
     * if key events were dispatched or no input connection is active.
     */
    fun moveCursorHorizontally(deltaSteps: Int, fallbackSelection: K3TextRange): Int? {
        if (deltaSteps == 0) return null
        val ic = ic.get() ?: return null
        if (info.isRawInputEditor) {
            val keyCode = if (deltaSteps < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
            repeat(abs(deltaSteps)) {
                sendDownUpKeyEvent(keyCode)
            }
            return null
        }

        val fetchChars = max(64, abs(deltaSteps) * 6)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val surrounding = try {
                ic.getSurroundingText(fetchChars, fetchChars, 0)
            } catch (_: Throwable) {
                null
            }
            if (surrounding != null && surrounding.offset >= 0 &&
                surrounding.selectionStart >= 0 && surrounding.selectionEnd >= 0
            ) {
                val text = surrounding.text.toString()
                val newRelPos = computeHorizontalCursorTarget(
                    text = text,
                    selStartInText = surrounding.selectionStart,
                    selEndInText = surrounding.selectionEnd,
                    deltaSteps = deltaSteps,
                )
                val targetAbs = (surrounding.offset + newRelPos).coerceAtLeast(0)
                val currentStartAbs = surrounding.offset + surrounding.selectionStart
                val currentEndAbs = surrounding.offset + surrounding.selectionEnd
                if (targetAbs != currentStartAbs || currentStartAbs != currentEndAbs) {
                    ic.setSelection(targetAbs, targetAbs)
                }
                return targetAbs
            }
        }

        // Fallback for pre-API 31 or editors that return null from getSurroundingText
        if (fallbackSelection.start < 0 || fallbackSelection.end < 0) return null
        val before = ic.getTextBeforeCursor(fetchChars, 0)?.toString() ?: ""
        val selected = ic.getSelectedText(0)?.toString() ?: ""
        val after = ic.getTextAfterCursor(fetchChars, 0)?.toString() ?: ""
        val combined = before + selected + after
        val minSel = min(fallbackSelection.start, fallbackSelection.end)
        val selStartInCombined = before.length
        val selEndInCombined = before.length + selected.length
        val newRelPos = computeHorizontalCursorTarget(
            text = combined,
            selStartInText = selStartInCombined,
            selEndInText = selEndInCombined,
            deltaSteps = deltaSteps,
        )
        val baseOffset = (minSel - before.length).coerceAtLeast(0)
        val targetAbs = (baseOffset + newRelPos).coerceAtLeast(0)
        if (targetAbs != fallbackSelection.start || fallbackSelection.start != fallbackSelection.end) {
            ic.setSelection(targetAbs, targetAbs)
        }
        return targetAbs
    }

    fun performClipboardCopy(): Boolean {
        val ic = ic.get() ?: return false
        return ic.performContextMenuAction(android.R.id.copy)
    }

    fun performClipboardCut(): Boolean {
        val ic = ic.get() ?: return false
        return ic.performContextMenuAction(android.R.id.cut)
    }

    fun performClipboardPaste(): Boolean {
        val ic = ic.get() ?: return false
        return ic.performContextMenuAction(android.R.id.paste)
    }

    fun performClipboardPasteMedia(item: ClipboardItem): Boolean {
        val ic = ic.get() ?: return false
        val uri = item.uri ?: return false
        val mimeTypes = item.mimeTypes
        val id = ContentUris.parseId(uri)
        val appContext = FlorisApplication.getHack() // TODO this is a hack
        val file = ClipboardFileStorage.getFileForId(appContext, id)
        if (!file.exists()) return false
        val inputContentInfo = InputContentInfoCompat(
            uri,
            ClipDescription("clipboard media file", mimeTypes.toTypedArray()),
            null,
        )
        ic.finishComposingText()
        val flags = InputConnectionCompat.INPUT_CONTENT_GRANT_READ_URI_PERMISSION
        return InputConnectionCompat.commitContent(ic, info.base, inputContentInfo, flags, null)
    }

    fun performSelectAll(): Boolean {
        val ic = ic.get() ?: return false
        ic.finishComposingText()
        return if (info.isRawInputEditor) {
            sendDownUpKeyEvent(KeyEvent.KEYCODE_A, meta(ctrl = true))
        } else {
            ic.performContextMenuAction(android.R.id.selectAll)
        }
    }

    fun performTextShare(): Boolean {
        val selectedText = getSurroundingText(0, 0).textSelected

        if (selectedText.isEmpty()) return false

        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, selectedText)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }

        val chooser = Intent.createChooser(intent, null).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }

        return try {
            val appContext = FlorisApplication.getHack()  // TODO this is a hack
            appContext.startActivity(chooser)
            true
        } catch (e: Exception) {
            false
        }
    }

    fun performUndo(): Boolean {
        return sendDownUpKeyEvent(KeyEvent.KEYCODE_Z, meta(ctrl = true))
    }

    fun performRedo(): Boolean {
        return sendDownUpKeyEvent(KeyEvent.KEYCODE_Z, meta(ctrl = true, shift = true))
    }

    fun performEditorAction(action: ImeOptions.Action) {
        val ic = ic.get() ?: return
        ic.performEditorAction(action.toInt())
    }

    private fun meta(
        ctrl: Boolean = false,
        alt: Boolean = false,
        shift: Boolean = false,
    ): Int {
        var metaState = 0
        if (ctrl) {
            metaState = KeyEvent.META_CTRL_ON or KeyEvent.META_CTRL_LEFT_ON
        }
        if (alt) {
            metaState = metaState or KeyEvent.META_ALT_ON or KeyEvent.META_ALT_LEFT_ON
        }
        if (shift) {
            metaState = metaState or KeyEvent.META_SHIFT_ON or KeyEvent.META_SHIFT_LEFT_ON
        }
        return metaState
    }

    private fun InputConnection.sendDownKeyEvent(keyCode: Int, metaState: Int, downTime: Long) {
        sendKeyEvent(
            KeyEvent(
                downTime, downTime,
                KeyEvent.ACTION_DOWN, keyCode, 0, metaState, KeyCharacterMap.VIRTUAL_KEYBOARD, 0,
                KeyEvent.FLAG_SOFT_KEYBOARD or KeyEvent.FLAG_KEEP_TOUCH_MODE
            )
        )
    }

    private fun InputConnection.sendUpKeyEvent(keyCode: Int, metaState: Int, downTime: Long, upTime: Long) {
        sendKeyEvent(
            KeyEvent(
                downTime, upTime,
                KeyEvent.ACTION_UP, keyCode, 0, metaState, KeyCharacterMap.VIRTUAL_KEYBOARD, 0,
                KeyEvent.FLAG_SOFT_KEYBOARD or KeyEvent.FLAG_KEEP_TOUCH_MODE
            )
        )
    }

    fun sendDownUpKeyEvent(keyCode: Int, metaState: Int = 0): Boolean {
        val ic = ic.get() ?: return false
        val downTime = SystemClock.uptimeMillis()
        ic.sendDownKeyEvent(keyCode, metaState, downTime)
        val upTime = SystemClock.uptimeMillis()
        ic.sendUpKeyEvent(keyCode, metaState, downTime, upTime)
        return true
    }

    override fun setComposition(newComposition: K3TextRange?) {
        val ic = ic.get() ?: return
        if (newComposition == null || newComposition.isCollapsed()) {
            ic.finishComposingText()
        } else {
            ic.setComposingRegion(newComposition.start, newComposition.end)
        }
    }

    private inline fun InputConnection.batchEdit(block: () -> Unit) {
        contract {
            callsInPlace(block, InvocationKind.EXACTLY_ONCE)
        }
        requestCursorUpdates(0)
        beginBatchEdit()
        block()
        endBatchEdit()
        requestCursorUpdates(CURSOR_UPDATES)
    }

    companion object {
        /**
         * The input connection update cursor flags.
         *
         * MUST NOT contain filter flags, as these behave strangely with some editors!!
         */
        const val CURSOR_UPDATES = InputConnection.CURSOR_UPDATE_MONITOR or InputConnection.CURSOR_UPDATE_IMMEDIATE

        val Disconnected = ImeEditor(
            ic = WeakReference(null),
            info = FlorisEditorInfo.Unspecified,
        )

        /**
         * Pure grapheme-aware cursor stepping helper over a local text window.
         *
         * - Collapses a non-empty selection to its leading/trailing edge on the first step.
         * - Steps by Unicode grapheme clusters (`BreakIterator.getCharacterInstance()`) so
         *   emojis and surrogate pairs are never split in half.
         * - Clamps cleanly within `[0, text.length]`.
         */
        internal fun computeHorizontalCursorTarget(
            text: String,
            selStartInText: Int,
            selEndInText: Int,
            deltaSteps: Int,
        ): Int {
            val len = text.length
            val minSel = min(selStartInText, selEndInText).coerceIn(0, len)
            val maxSel = max(selStartInText, selEndInText).coerceIn(0, len)
            if (deltaSteps == 0) return minSel

            var pos: Int
            var remaining = abs(deltaSteps)
            if (minSel != maxSel) {
                pos = if (deltaSteps < 0) minSel else maxSel
                remaining--
            } else {
                pos = minSel
            }
            if (remaining == 0) return pos

            val bi = BreakIterator.getCharacterInstance()
            bi.setText(text)
            if (deltaSteps < 0) {
                while (remaining > 0 && pos > 0) {
                    val prev = bi.preceding(pos)
                    if (prev == BreakIterator.DONE) break
                    pos = prev
                    remaining--
                }
            } else {
                while (remaining > 0 && pos < len) {
                    val next = bi.following(pos)
                    if (next == BreakIterator.DONE) break
                    pos = next
                    remaining--
                }
            }
            return pos.coerceIn(0, len)
        }
    }
}
