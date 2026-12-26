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

    test("Browser URI/search fields auto-capitalize search queries but never alter URLs") {
        ImeController.shouldAutoCapitalizeStandaloneI("i", " ", isUriField = true) shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("how do i", " ", isUriField = true) shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("i", "'", isUriField = true) shouldBe true
        ImeController.shouldAutoCapitalizeStandaloneI("site.com/i", ".", isUriField = true) shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("site.com/i", " ", isUriField = true) shouldBe false
        ImeController.shouldAutoCapitalizeStandaloneI("https://i", ".", isUriField = true) shouldBe false
    }
})
