package dev.patrickgold.florisboard.ime.nlp

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import dev.patrickgold.florisboard.ime.keyboard3.ImeLayerIds
import dev.patrickgold.florisboard.ime.keyboard3.hint.LongPressKeyHintPlacement
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchKey
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchKeyboard
import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchLayer
import dev.patrickgold.florisboard.ime.media.emoji.EmojiSuggestionProvider
import dev.patrickgold.florisboard.ime.nlp.latin.WordSuggestionEngine
import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.floats.shouldBeGreaterThan
import io.kotest.matchers.shouldBe
import org.k3lp.lib.meta.source.SourceFileRef
import org.k3lp.lib.text.asK3String
import org.k3lp.model.key.K3Key
import org.k3lp.model.key.K3KeyId
import java.util.Locale

private data object TestSourceRef : SourceFileRef

class AdaptiveHitboxAndEmojiTest : FunSpec({
    fun makeLetterKey(ch: Char, left: Float, top: Float, w: Float = 0.10f, h: Float = 0.25f): TouchKey {
        val rect = Rect(left, top, left + w, top + h)
        val output = ch.toString().asK3String()
        return TouchKey(
            bounds = rect,
            hitbox = rect,
            display = output,
            attrs = K3Key(id = K3KeyId(ch.toString()), output = output, origin = TestSourceRef),
            flick = null,
            isShiftKey = false,
            isRepeatable = false,
            isSuitableForSpaceBarDisplayOverride = false,
            isSuitableForSimplePopup = true,
            isSuitableForExtendedPopup = false,
            extendedPopupKeys = emptyList(),
            longPressKeyHint = null,
            longPressKeyHintPlacement = LongPressKeyHintPlacement.entries.first(),
            shouldOverrideDisplayWithMultiTapKeys = false,
            shouldHighlightPendingMultiTapKey = false,
            multiTapKeys = emptyList(),
        )
    }

    test("WordSuggestionEngine computes strong continuation weights after prefix") {
        val dict = mapOf(
            "the" to 255,
            "there" to 240,
            "they" to 240,
            "that" to 245,
            "this" to 240,
            "think" to 230,
        )
        val engine = WordSuggestionEngine(dict, Locale.US)
        val weightsAfterTh = engine.computeNextLetterWeights("th")
        weightsAfterTh['e' - 'a'] shouldBeGreaterThan 0.8f
        weightsAfterTh['a' - 'a'] shouldBeGreaterThan 0.5f
        weightsAfterTh['i' - 'a'] shouldBeGreaterThan 0.5f
        weightsAfterTh['r' - 'a'] shouldBe 0f
        weightsAfterTh['z' - 'a'] shouldBe 0f
    }

    test("TouchKeyboard.findKeyAdaptive biases border taps toward probable next letter but never overrides center taps") {
        val keyE = makeLetterKey('e', left = 0.20f, top = 0.0f) // center (0.25, 0.125)
        val keyR = makeLetterKey('r', left = 0.30f, top = 0.0f) // center (0.35, 0.125)
        val kb = TouchKeyboard(
            layers = mapOf(ImeLayerIds.Base to TouchLayer(listOf(keyE, keyR))),
            rowCount = 4,
            minDeviceWidthMm = 0,
        )
        val weights = FloatArray(26).apply {
            this['e' - 'a'] = 1.0f
            this['r' - 'a'] = 0.0f
        }

        // Border tap slightly inside R's left edge (x = 0.308, right next to E/R boundary at 0.30) -> snaps to E
        val borderHit = kb.findKeyAdaptive(ImeLayerIds.Base, Offset(0.308f, 0.125f), weights)
        (borderHit?.attrs?.output as? org.k3lp.lib.text.K3String)?.toText() shouldBe "e"

        // Deliberate dead-center tap on R (x = 0.35) -> ALWAYS stays R despite E having weight 1.0
        val centerHit = kb.findKeyAdaptive(ImeLayerIds.Base, Offset(0.35f, 0.125f), weights)
        (centerHit?.attrs?.output as? org.k3lp.lib.text.K3String)?.toText() shouldBe "r"
    }

    test("EmojiSuggestionProvider extracts contextual words (with or without trailing space) and matches plural stems") {
        EmojiSuggestionProvider.extractContextualWord("want some pizza") shouldBe "pizza"
        EmojiSuggestionProvider.extractContextualWord("want some pizza ") shouldBe "pizza"
        EmojiSuggestionProvider.extractContextualWord("that was fire") shouldBe "fire"
        EmojiSuggestionProvider.extractContextualWord("hello   ") shouldBe null

        EmojiSuggestionProvider.lookupContextualEmojis("pizza") shouldBe listOf("🍕")
        EmojiSuggestionProvider.lookupContextualEmojis("pizzas") shouldBe listOf("🍕")
        EmojiSuggestionProvider.lookupContextualEmojis("fire") shouldBe listOf("🔥")
        EmojiSuggestionProvider.lookupContextualEmojis("thanks").first() shouldBe "🙏"
        EmojiSuggestionProvider.lookupContextualEmojis("qwertyxyz") shouldBe emptyList()
    }
})
