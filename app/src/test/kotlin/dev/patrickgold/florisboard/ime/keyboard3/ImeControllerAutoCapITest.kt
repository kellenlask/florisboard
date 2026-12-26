package dev.patrickgold.florisboard.ime.keyboard3

import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.shouldBe

class ImeControllerAutoCapITest : FunSpec({
    test("Auto-capitalizes standalone English 'i' before space, punctuation, or apostrophe") {
        ImeController.shouldAutoCapitalizeStandaloneI("i", " ") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("hello i", " ") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("(i", " ") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("\"i", " ") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("neither do i", ".") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("me and i", ",") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("hello i", "\n") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("hello i", "'") shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("i", "’") shouldBe true
    }

    test("Does not auto-capitalize 'i' inside words, after digits/apostrophes, or before letters") {
        ImeController.shouldAutoCapitalizeStandaloneI("hi", " ") shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("a1i", " ") shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("x'i", " ") shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("hello I", " ") shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("hello i", "n") shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("hello i", "s") shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("", " ") shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("hello ", " ") shouldBe false
    }
})
