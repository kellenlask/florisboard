package dev.patrickgold.florisboard.ime.keyboard3.interaction

import androidx.compose.ui.geometry.Rect
import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.shouldBe

class PointerTrackerSpaceScrubTest : FunSpec({
    val spaceBounds = Rect(left = 0.25f, top = 0.75f, right = 0.75f, bottom = 1.00f)
    val deadzonePx = 40f

    test("Activates on clean horizontal drag inside the lower/middle spacebar zone") {
        PointerTracker.shouldActivateSpaceBarScrub(
            downNormX = 0.50f,
            downNormY = 0.88f,
            moveNormY = 0.88f,
            keyBounds = spaceBounds,
            dxPx = 50f,
            dyPx = 5f,
            deadzonePx = deadzonePx,
        ) shouldBe true
    }

    test("Rejects touches grazing the top 32% of the spacebar near bottom-row letters") {
        PointerTracker.shouldActivateSpaceBarScrub(
            downNormX = 0.50f,
            downNormY = 0.80f, // 20% down from top -> inside top 32% exclusion strip
            moveNormY = 0.80f,
            keyBounds = spaceBounds,
            dxPx = 60f,
            dyPx = 0f,
            deadzonePx = deadzonePx,
        ) shouldBe false
    }

    test("Rejects touches near the extreme left/right corners of the spacebar") {
        PointerTracker.shouldActivateSpaceBarScrub(
            downNormX = 0.27f, // within 8% left edge
            downNormY = 0.90f,
            moveNormY = 0.90f,
            keyBounds = spaceBounds,
            dxPx = 60f,
            dyPx = 0f,
            deadzonePx = deadzonePx,
        ) shouldBe false
    }

    test("Rejects diagonal upward drags moving toward the letter rows") {
        PointerTracker.shouldActivateSpaceBarScrub(
            downNormX = 0.50f,
            downNormY = 0.88f,
            moveNormY = 0.80f,
            keyBounds = spaceBounds,
            dxPx = 50f,
            dyPx = -40f, // 50 < 40 * 1.6
            deadzonePx = deadzonePx,
        ) shouldBe false

        PointerTracker.shouldActivateSpaceBarScrub(
            downNormX = 0.50f,
            downNormY = 0.88f,
            moveNormY = 0.72f, // crossed above spacebar top
            keyBounds = spaceBounds,
            dxPx = 80f,
            dyPx = -20f,
            deadzonePx = deadzonePx,
        ) shouldBe false
    }
})
