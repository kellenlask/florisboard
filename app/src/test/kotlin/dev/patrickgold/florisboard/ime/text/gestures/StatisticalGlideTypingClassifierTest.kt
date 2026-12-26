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

package dev.patrickgold.florisboard.ime.text.gestures

import dev.patrickgold.florisboard.ime.core.Subtype
import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.collections.shouldContain
import io.kotest.matchers.shouldBe

class StatisticalGlideTypingClassifierTest : FunSpec({
    val keyboardWidth = 1080f
    val keyboardHeight = 660f
    val keyHeight = keyboardHeight / 4f

    fun buildLayout(rows: List<String>): List<GlideKey> {
        val keys = ArrayList<GlideKey>()
        val keyWidth = keyboardWidth / 10f
        for ((rowIndex, rowStr) in rows.withIndex()) {
            val rowOffsetX = (keyboardWidth - rowStr.length * keyWidth) / 2f
            val centerY = rowIndex * keyHeight + keyHeight / 2f
            for ((colIndex, ch) in rowStr.withIndex()) {
                val centerX = rowOffsetX + colIndex * keyWidth + keyWidth / 2f
                keys.add(
                    GlideKey(
                        code = ch.code,
                        centerX = centerX,
                        centerY = centerY,
                        width = keyWidth,
                        height = keyHeight,
                    )
                )
            }
        }
        return keys
    }

    fun simulateSwipe(
        classifier: StatisticalGlideTypingClassifier,
        layout: List<GlideKey>,
        keySequence: String,
        stepsPerSegment: Int = 12,
    ): List<String> {
        classifier.clear()
        val keyMap = layout.associateBy { it.code.toChar() }
        val waypoints = keySequence.mapNotNull { keyMap[it] }
        for (i in 0 until waypoints.size - 1) {
            val from = waypoints[i]
            val to = waypoints[i + 1]
            for (step in 0 until stepsPerSegment) {
                val t = step.toFloat() / stepsPerSegment
                val x = from.centerX + (to.centerX - from.centerX) * t
                val y = from.centerY + (to.centerY - from.centerY) * t
                classifier.addGesturePoint(GlideTypingGesture.Detector.Position(x, y))
            }
        }
        waypoints.lastOrNull()?.let { last ->
            classifier.addGesturePoint(GlideTypingGesture.Detector.Position(last.centerX, last.centerY))
        }
        return classifier.getSuggestions(8, true)
    }

    val qwertyLayout = buildLayout(
        listOf(
            "qwertyuiop",
            "asdfghjkl",
            "zxcvbnm",
        )
    )

    val spanishLayout = buildLayout(
        listOf(
            "qwertyuiop",
            "asdfghjklñ",
            "zxcvbnm",
        )
    )

    val azertyLayout = buildLayout(
        listOf(
            "azertyuiop",
            "qsdfghjklm",
            "wxcvbn",
        )
    )

    test("English QWERTY classifies standard words, contractions, and double-letter words without duplicates") {
        val enWords = mapOf(
            "hello" to 240,
            "help" to 248,
            "world" to 251,
            "don't" to 253,
            "pool" to 227,
            "poll" to 220,
        )
        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { enWords.keys.toList() },
            frequencyProvider = { _, w -> (enWords[w] ?: 1) / 255.0 },
        )
        classifier.setLayout(qwertyLayout, Subtype.PRESET_ENGLISH)

        val helloCandidates = simulateSwipe(classifier, qwertyLayout, "helo")
        helloCandidates.first() shouldBe "hello"
        helloCandidates.distinct().size shouldBe helloCandidates.size

        val dontCandidates = simulateSwipe(classifier, qwertyLayout, "dont")
        dontCandidates.first() shouldBe "don't"

        val worldCandidates = simulateSwipe(classifier, qwertyLayout, "world")
        worldCandidates.first() shouldBe "world"
    }

    test("Spanish QWERTY classifies words with ñ and acute vowel accents") {
        val esWords = mapOf(
            "mañana" to 211,
            "niño" to 200,
            "español" to 172,
            "corazón" to 201,
            "también" to 217,
            "hola" to 219,
            "gracias" to 222,
        )
        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { esWords.keys.toList() },
            frequencyProvider = { _, w -> (esWords[w] ?: 1) / 255.0 },
        )
        classifier.setLayout(spanishLayout, Subtype.PRESET_SPANISH)

        simulateSwipe(classifier, spanishLayout, "mañana").first() shouldBe "mañana"
        simulateSwipe(classifier, spanishLayout, "niño").first() shouldBe "niño"
        simulateSwipe(classifier, spanishLayout, "corazon").first() shouldBe "corazón"
        simulateSwipe(classifier, spanishLayout, "tambien").first() shouldBe "también"
    }

    test("French AZERTY classifies words with diacritics, ligatures (œ/æ), and contractions") {
        val frWords = mapOf(
            "français" to 183,
            "cœur" to 196,
            "œuvre" to 174,
            "être" to 228,
            "déjà" to 214,
            "bonjour" to 210,
            "aujourd'hui" to 207,
        )
        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { frWords.keys.toList() },
            frequencyProvider = { _, w -> (frWords[w] ?: 1) / 255.0 },
        )
        classifier.setLayout(azertyLayout, Subtype.PRESET_FRENCH)

        simulateSwipe(classifier, azertyLayout, "francais").first() shouldBe "français"
        simulateSwipe(classifier, azertyLayout, "coeur").first() shouldBe "cœur"
        simulateSwipe(classifier, azertyLayout, "oeuvre").first() shouldBe "œuvre"
        simulateSwipe(classifier, azertyLayout, "etre") shouldContain "être"
        simulateSwipe(classifier, azertyLayout, "deja").first() shouldBe "déjà"
        simulateSwipe(classifier, azertyLayout, "aujourdhui").first() shouldBe "aujourd'hui"
    }

    test("Newly added user dictionary words appear in glide typing after setWordData refresh") {
        val dynamicWords = linkedMapOf(
            "hello" to 240,
            "keller" to 180,
            "world" to 251,
        )
        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { dynamicWords.keys.toList() },
            frequencyProvider = { _, w -> (dynamicWords[w] ?: 1) / 255.0 },
        )
        classifier.setLayout(qwertyLayout, Subtype.PRESET_ENGLISH)

        // Before adding "Kellen", it is not returned
        simulateSwipe(classifier, qwertyLayout, "kellen").contains("Kellen") shouldBe false

        // Simulate adding "Kellen" to the user dictionary and refreshing word data
        dynamicWords["Kellen"] = 220
        classifier.setWordData(Subtype.PRESET_ENGLISH)

        simulateSwipe(classifier, qwertyLayout, "kellen").first() shouldBe "Kellen"
    }

    test("Turning-point precision distinguishes deliberate detours from higher-frequency subsequence impostors") {
        val words = mapOf(
            "sir" to 250,
            "zephyr" to 145,
            "bean" to 245,
            "began" to 190,
            "sand" to 245,
            "stand" to 200,
            "tick" to 245,
            "think" to 205,
        )
        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { words.keys.toList() },
            frequencyProvider = { _, w -> (words[w] ?: 1) / 255.0 },
        )
        classifier.setLayout(qwertyLayout, Subtype.PRESET_ENGLISH)

        simulateSwipe(classifier, qwertyLayout, "zephyr").first() shouldBe "zephyr"
        simulateSwipe(classifier, qwertyLayout, "began").first() shouldBe "began"
        simulateSwipe(classifier, qwertyLayout, "stand").first() shouldBe "stand"
        simulateSwipe(classifier, qwertyLayout, "think").first() shouldBe "think"
    }

    test("Unlearned all-caps acronyms are demoted in glide typing and unlocked once learned") {
        val words = mapOf(
            "and" to 247,
            "ABS" to 134,
            "pad" to 195,
            "PDF" to 138,
            "Mississippi" to 170,
        )
        val personalBoosts = mutableMapOf<String, Float>()
        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { words.keys.toList() },
            frequencyProvider = { _, w -> (words[w] ?: 1) / 255.0 },
            contextBoostProvider = { _, _, w -> personalBoosts[w.lowercase()] ?: 0f },
        )
        classifier.setLayout(qwertyLayout, Subtype.PRESET_ENGLISH)

        // Proper noun returns canonical casing even for a lowercase swipe path
        simulateSwipe(classifier, qwertyLayout, "mississippi").first() shouldBe "Mississippi"

        // Left-shifted swipe between "and" and "ABS" should strongly favor "and" over unlearned "ABS"
        val keyA = qwertyLayout.first { it.code == 'a'.code }
        val keyB = qwertyLayout.first { it.code == 'b'.code }
        val keyN = qwertyLayout.first { it.code == 'n'.code }
        val keyS = qwertyLayout.first { it.code == 's'.code }
        val keyD = qwertyLayout.first { it.code == 'd'.code }
        classifier.clear()
        val midBN = GlideTypingGesture.Detector.Position(
            x = keyB.centerX * 0.65f + keyN.centerX * 0.35f,
            y = keyB.centerY,
        )
        val midSD = GlideTypingGesture.Detector.Position(
            x = keyS.centerX * 0.65f + keyD.centerX * 0.35f,
            y = keyS.centerY,
        )
        val pts = listOf(
            GlideTypingGesture.Detector.Position(keyA.centerX, keyA.centerY),
            midBN,
            midSD,
        )
        for (i in 0 until pts.lastIndex) {
            val a = pts[i]
            val b = pts[i + 1]
            for (s in 0..8) {
                val t = s / 8f
                classifier.addGesturePoint(
                    GlideTypingGesture.Detector.Position(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t),
                    force = i == pts.lastIndex - 1 && s == 8,
                )
            }
        }
        classifier.getSuggestions(5, true).first() shouldBe "and"

        // Once the user learns an acronym (e.g. "PDF"), the glide penalty lifts and clean swipes select it
        personalBoosts["pdf"] = 1.4f
        classifier.invalidateSuggestionCache()
        simulateSwipe(classifier, qwertyLayout, "pdf").first() shouldBe "PDF"
    }
})
