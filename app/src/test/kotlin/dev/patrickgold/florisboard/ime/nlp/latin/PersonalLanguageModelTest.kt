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

package dev.patrickgold.florisboard.ime.nlp.latin

import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.text.gestures.GlideKey
import dev.patrickgold.florisboard.ime.text.gestures.GlideTypingGesture
import dev.patrickgold.florisboard.ime.text.gestures.StatisticalGlideTypingClassifier
import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.collections.shouldContain
import io.kotest.matchers.collections.shouldNotContain
import io.kotest.matchers.floats.shouldBeGreaterThan
import io.kotest.matchers.floats.shouldBeLessThanOrEqual
import io.kotest.matchers.shouldBe
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.file.Files
import java.util.Locale

class PersonalLanguageModelTest : FunSpec({
    test("Text extraction helpers respect spaces, contractions, and sentence boundaries") {
        PersonalLanguageModel.extractPreviousWordForGlide("I ") shouldBe "I"
        PersonalLanguageModel.extractPreviousWordForGlide("I") shouldBe "I"
        PersonalLanguageModel.extractPreviousWordForGlide("don't ") shouldBe "don't"
        PersonalLanguageModel.extractPreviousWordForGlide("Hello. ") shouldBe null
        PersonalLanguageModel.extractPreviousWordForGlide("Hello!\n") shouldBe null
        PersonalLanguageModel.extractPreviousWordForGlide("") shouldBe null

        PersonalLanguageModel.extractPreviousWordBeforeActive("see you ") shouldBe "you"
        PersonalLanguageModel.extractPreviousWordBeforeActive("see yo") shouldBe "see"
        PersonalLanguageModel.extractPreviousWordBeforeActive("Hello. wo") shouldBe null
        PersonalLanguageModel.extractPreviousWordBeforeActive("hello") shouldBe null

        PersonalLanguageModel.extractCompletedWordAndPrev("see you") shouldBe ("see" to "you")
        PersonalLanguageModel.extractCompletedWordAndPrev("hello") shouldBe (null to "hello")
        PersonalLanguageModel.extractCompletedWordAndPrev("Hello. world") shouldBe (null to "world")
    }

    test("Unigram and bigram learning, undo, removal, and disk persistence work end-to-end") {
        val tempDir = Files.createTempDirectory("kboard_lm_test").toFile()
        val file = File(tempDir, "en.json")
        try {
            val model = PersonalLanguageModel("en", Locale.ENGLISH, storageFile = file)
            model.rememberDisplayCase("Kellen")

            // Seed bigrams work on day 1
            model.getBigramBoost("I", "will") shouldBeGreaterThan 0f
            model.predictNextWords("thank", 3) shouldContain "you"

            // Personal learning outranks seed bigrams
            model.recordWord("Kellen", rawPrevWord = "hey", weight = 2.5f)
            model.recordWord("there", rawPrevWord = "hey", weight = 1.0f)
            model.predictNextWords("hey", 3) shouldBe listOf("Kellen", "there")

            // Correction flow: undo wrong word + record chosen word
            model.recordWord("well", rawPrevWord = "I", weight = 1.0f)
            model.undoWord("well", rawPrevWord = "I", weight = 1.0f)
            model.recordWord("will", rawPrevWord = "I", weight = 2.5f)
            model.unigramCount("well") shouldBe 0f
            model.bigramCount("I", "well") shouldBe 0f
            model.getContextBoost("I", "will") shouldBeGreaterThan model.getContextBoost("I", "well")

            // Boosts remain safely bounded even after heavy repetition
            repeat(200) {
                model.recordWord("kellen", rawPrevWord = "hey", weight = 1.0f)
            }
            model.getUnigramBoost("kellen") shouldBeLessThanOrEqual 2.21f
            model.getBigramBoost("hey", "kellen") shouldBeLessThanOrEqual 3.21f

            // Disk persistence round-trip
            model.saveToDiskIfDirty()
            file.exists() shouldBe true
            val reloaded = PersonalLanguageModel("en", Locale.ENGLISH, storageFile = file)
            reloaded.bigramCount("I", "will") shouldBeGreaterThan 2.0f
            reloaded.predictNextWords("hey", 2).first().lowercase() shouldBe "kellen"

            // Permanent removal wipes unigram and bigram entries
            reloaded.removeWord("kellen")
            reloaded.unigramCount("kellen") shouldBe 0f
            reloaded.bigramCount("hey", "kellen") shouldBe 0f
            reloaded.predictNextWords("hey", 5) shouldNotContain "kellen"
            reloaded.predictNextWords("hey", 5) shouldNotContain "Kellen"
        } finally {
            tempDir.deleteRecursively()
        }
    }

    test("Personal and bigram context disambiguates near-identical glide paths without hijacking distinct swipes") {
        val serializer = MapSerializer(String.serializer(), Int.serializer())
        val raw = File("src/main/assets/ime/dict/data.json").readText()
        val dict = LinkedHashMap(Json.decodeFromString(serializer, raw)).apply {
            put("Kellen", 220)
        }
        val wordList = dict.keys.toList()
        val model = PersonalLanguageModel("en", Locale.ENGLISH)

        val rows = listOf("qwertyuiop", "asdfghjkl", "zxcvbnm")
        val kbW = 1080f
        val kbH = 520f
        val keyW = kbW / 10f
        val keyH = kbH / 4f
        val layout = buildList {
            for ((r, row) in rows.withIndex()) {
                val offset = (kbW - row.length * keyW) / 2f
                for ((c, ch) in row.withIndex()) {
                    add(
                        GlideKey(
                            code = ch.code,
                            centerX = offset + c * keyW + keyW / 2f,
                            centerY = r * keyH + keyH / 2f,
                            width = keyW,
                            height = keyH,
                        )
                    )
                }
            }
        }
        val keyByChar = layout.associateBy { it.code.toChar() }

        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { wordList },
            frequencyProvider = { _, w -> (dict[w] ?: 0) / 255.0 },
            contextBoostProvider = { _, prev, w -> model.getContextBoost(prev, w) },
        )
        classifier.setLayout(layout, Subtype.PRESET_ENGLISH)

        fun swipePath(vararg pts: Pair<Float, Float>, prevWord: String?): List<String> {
            classifier.clear()
            for (i in pts.indices) {
                classifier.addGesturePoint(
                    GlideTypingGesture.Detector.Position(pts[i].first, pts[i].second),
                    force = i == pts.lastIndex,
                )
            }
            return classifier.getSuggestions(5, gestureCompleted = true, previousWord = prevWord)
        }

        // Swipe halfway between "our" and "or": o -> slight dip toward u -> r
        val oKey = keyByChar.getValue('o')
        val uKey = keyByChar.getValue('u')
        val rKey = keyByChar.getValue('r')
        val midOU = (oKey.centerX * 0.6f + uKey.centerX * 0.4f) to (oKey.centerY + 4f)

        // Teach personal bigram "in our"
        model.recordWord("our", rawPrevWord = "in", weight = 2.5f)
        val afterIn = swipePath(
            oKey.centerX to oKey.centerY,
            midOU,
            rKey.centerX to rKey.centerY,
            prevWord = "in",
        )
        afterIn.first().lowercase() shouldBe "our"

        // Meanwhile, a totally different swipe ("hello") after "in" must NOT be hijacked by "our"
        val hKey = keyByChar.getValue('h')
        val eKey = keyByChar.getValue('e')
        val lKey = keyByChar.getValue('l')
        val helloRes = swipePath(
            hKey.centerX to hKey.centerY,
            eKey.centerX to eKey.centerY,
            lKey.centerX to lKey.centerY,
            oKey.centerX to oKey.centerY,
            prevWord = "in",
        )
        helloRes.first().lowercase() shouldBe "hello"
    }

    test("WordSuggestionEngine prioritizes personally boosted completions and corrections") {
        val dict = mapOf(
            "kale" to 210,
            "kellen" to 190,
            "kelly" to 205,
            "will" to 230,
            "well" to 235,
        )
        val engine = WordSuggestionEngine(dict, Locale.ENGLISH)
        val model = PersonalLanguageModel("en", Locale.ENGLISH)

        // Before learning, "kelly" (205) outranks "kellen" (190) for prefix "kel"
        engine.suggest("kel", 3).first().word shouldBe "kelly"

        // After learning "kellen", it bubbles to #1
        model.recordWord("kellen", weight = 3.0f)
        val boosted = engine.suggest("kel", 3) { model.getContextBoost(null, it) }
        boosted.first().word shouldBe "kellen"
    }
})
