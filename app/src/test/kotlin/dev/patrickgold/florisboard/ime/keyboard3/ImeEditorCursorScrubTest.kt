package dev.patrickgold.florisboard.ime.keyboard3

import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.shouldBe

class ImeEditorCursorScrubTest : FunSpec({
    test("Steps cleanly left and right across ASCII text and clamps at boundaries") {
        val text = "hello world"
        ImeEditor.computeHorizontalCursorTarget(text, 5, 5, -1) shouldBe 4
        ImeEditor.computeHorizontalCursorTarget(text, 5, 5, -3) shouldBe 2
        ImeEditor.computeHorizontalCursorTarget(text, 5, 5, -20) shouldBe 0
        ImeEditor.computeHorizontalCursorTarget(text, 0, 0, -1) shouldBe 0

        ImeEditor.computeHorizontalCursorTarget(text, 5, 5, 1) shouldBe 6
        ImeEditor.computeHorizontalCursorTarget(text, 5, 5, 4) shouldBe 9
        ImeEditor.computeHorizontalCursorTarget(text, 5, 5, 20) shouldBe text.length
        ImeEditor.computeHorizontalCursorTarget(text, text.length, text.length, 1) shouldBe text.length
    }

    test("Collapses non-empty selection to its leading or trailing edge on first step") {
        val text = "hello world"
        // Selected "world" [6..11]
        ImeEditor.computeHorizontalCursorTarget(text, 6, 11, -1) shouldBe 6
        ImeEditor.computeHorizontalCursorTarget(text, 6, 11, -2) shouldBe 5
        ImeEditor.computeHorizontalCursorTarget(text, 6, 11, 1) shouldBe 11
        // Reversed selection [11..6]
        ImeEditor.computeHorizontalCursorTarget(text, 11, 6, -1) shouldBe 6
        ImeEditor.computeHorizontalCursorTarget(text, 11, 6, 1) shouldBe 11
    }

    test("Steps over surrogate-pair emojis as whole grapheme clusters without splitting") {
        val text = "hi 😀 ok"
        // "hi " = indices 0..2, 😀 = indices 3..4 (UTF-16 surrogate pair), " ok" = indices 5..7
        ImeEditor.computeHorizontalCursorTarget(text, 3, 3, 1) shouldBe 5
        ImeEditor.computeHorizontalCursorTarget(text, 5, 5, -1) shouldBe 3
        ImeEditor.computeHorizontalCursorTarget(text, 3, 3, 2) shouldBe 6
        ImeEditor.computeHorizontalCursorTarget(text, 6, 6, -2) shouldBe 3
    }
})
