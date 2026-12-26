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

    test("Bundled English n-gram asset loads quickly and provides day-1 bigram and trigram predictions") {
        val ngramFile = File("src/main/assets/ime/dict/en_ngrams.txt")
        val startNs = System.nanoTime()
        val bundled = ngramFile.bufferedReader().use { BundledNgramModel.parse(it) }
        val loadMs = (System.nanoTime() - startNs) / 1_000_000.0
        println("BUNDLED NGRAM LOAD: ${bundled.bigramContextCount} bigram ctx, ${bundled.trigramContextCount} trigram ctx in ${"%.1f".format(loadMs)} ms")

        (bundled.bigramContextCount >= 5000) shouldBe true
        (bundled.trigramContextCount >= 100) shouldBe true

        val model = PersonalLanguageModel("en", Locale.ENGLISH).apply {
            bundledModel = bundled
        }

        // Day-1 bundled bigram predictions
        model.predictNextWords("credit", 3).first() shouldBe "card"
        model.predictNextWords("more", 3).first() shouldBe "than"
        model.predictNextWords("going", 3).first() shouldBe "to"
        model.predictNextWords("happy", 3).first() shouldBe "birthday"

        // Day-1 bundled trigram predictions outrank generic bigrams
        model.predictNextWords("my", 3, prevPrevWord = "on").first() shouldBe "way"
        model.predictNextWords("me", 3, prevPrevWord = "let").first() shouldBe "know"
        model.predictNextWords("forward", 3, prevPrevWord = "looking").first() shouldBe "to"
        model.predictNextWords("don't", 3, prevPrevWord = "i").first() shouldBe "know"
    }

    test("Personal trigrams learn, persist, undo, purge, and outrank bundled n-grams") {
        val tempFile = Files.createTempFile("personal_lm_trigram_test", ".json").toFile()
        tempFile.delete()
        try {
            val bundled = File("src/main/assets/ime/dict/en_ngrams.txt").bufferedReader().use {
                BundledNgramModel.parse(it)
            }
            val model = PersonalLanguageModel("en", Locale.ENGLISH, tempFile).apply {
                bundledModel = bundled
            }

            // 2-word context extraction respects sentence boundaries
            PersonalLanguageModel.extractContextWordsForGlide("on my ") shouldBe ("on" to "my")
            PersonalLanguageModel.extractContextWordsForGlide("Hello. my ") shouldBe (null to "my")
            PersonalLanguageModel.extractContextWordsBeforeActive("let me kn") shouldBe ("let" to "me")
            PersonalLanguageModel.extractCompletedWordAndContext("on my way") shouldBe Triple("on", "my", "way")

            // Teach a custom personal trigram "on my bike" -> should outrank bundled "on my way"
            model.recordWord("bike", rawPrevWord = "my", weight = 2.0f, rawPrevPrevWord = "on")
            model.trigramCount("on", "my", "bike") shouldBe 2.0f
            model.predictNextWords("my", 3, prevPrevWord = "on").first() shouldBe "bike"

            // Persist v2 model and reload cleanly
            model.saveToDiskIfDirty()
            val reloaded = PersonalLanguageModel("en", Locale.ENGLISH, tempFile).apply {
                bundledModel = bundled
            }
            reloaded.trigramCount("on", "my", "bike") shouldBe 2.0f
            reloaded.predictNextWords("my", 3, prevPrevWord = "on").first() shouldBe "bike"

            // Undo & removeWord clean up trigrams too
            reloaded.undoWord("bike", rawPrevWord = "my", weight = 1.0f, rawPrevPrevWord = "on")
            reloaded.trigramCount("on", "my", "bike") shouldBe 1.0f
            reloaded.removeWord("bike")
            reloaded.trigramCount("on", "my", "bike") shouldBe 0f
            reloaded.predictNextWords("my", 3, prevPrevWord = "on").first() shouldBe "way"

            // Stats snapshot, JSON export, and reset work cleanly
            reloaded.recordWord("coffee", rawPrevWord = "morning", weight = 2.0f, rawPrevPrevWord = "good")
            val stats = reloaded.snapshotStats(topLimit = 5)
            (stats.unigramCount >= 1) shouldBe true
            (stats.bigramEdgeCount >= 1) shouldBe true
            (stats.trigramEdgeCount >= 1) shouldBe true
            reloaded.exportJson().contains("coffee") shouldBe true
            reloaded.clearAll()
            reloaded.snapshotStats().unigramCount shouldBe 0
        } finally {
            tempFile.delete()
        }
    }
})
