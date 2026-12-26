package dev.patrickgold.florisboard.ime.text.gestures

import androidx.collection.SparseArrayCompat
import androidx.collection.set
import dev.patrickgold.florisboard.ime.core.Subtype
import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.doubles.shouldBeGreaterThanOrEqual
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import java.io.File
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Deterministic benchmark measuring real-world glide typing Top-1 and Top-3 accuracy
 * against the full 50,000-word English dictionary under realistic noisy, curved
 * human swipe trajectories (covering common words, confusable pairs, contractions,
 * and rare/user-added words).
 */
class GlideTypingAccuracyBenchmarkTest : FunSpec({
    val keyboardWidth = 1080f
    val keyboardHeight = 520f
    val keyHeight = keyboardHeight / 4f

    fun buildLayout(rows: List<String>): List<GlideKey> {
        val keys = mutableListOf<GlideKey>()
        val maxRowLen = rows.maxOf { it.length }
        val keyWidth = keyboardWidth / maxRowLen
        for ((rowIdx, row) in rows.withIndex()) {
            val rowOffset = (keyboardWidth - row.length * keyWidth) / 2f
            for ((colIdx, ch) in row.withIndex()) {
                keys.add(
                    GlideKey(
                        code = ch.code,
                        centerX = rowOffset + colIdx * keyWidth + keyWidth / 2f,
                        centerY = rowIdx * keyHeight + keyHeight / 2f,
                        width = keyWidth,
                        height = keyHeight,
                    )
                )
            }
        }
        return keys
    }

    val qwertyLayout = buildLayout(
        listOf(
            "qwertyuiop",
            "asdfghjkl",
            "zxcvbnm",
        )
    )

    fun Random.nextGaussian(): Float {
        val u1 = nextDouble().coerceAtLeast(1e-7)
        val u2 = nextDouble()
        return (sqrt(-2.0 * ln(u1)) * cos(2.0 * Math.PI * u2)).toFloat()
    }

    /**
     * Generates a realistic human thumb swipe for [word]:
     * - Gaussian landing/waypoint jitter (tighter at touchdown/lift-off, wider mid-swipe)
     * - Smooth Catmull-Rom spline passing through the jittered waypoints (curved like a real thumb
     *   without collapsing triangle apexes by 50% the way multi-pass Chaikin does)
     * - Slight corner-cut pull (12%) on intermediate turns
     */
    fun generateRealisticSwipe(
        layout: List<GlideKey>,
        word: String,
        rng: Random,
        jitterScale: Float,
    ): List<GlideTypingGesture.Detector.Position> {
        val keyMap = SparseArrayCompat<GlideKey>().apply {
            for (k in layout) this[k.code] = k
        }
        val keyW = layout.first().width
        val keyH = layout.first().height

        val targetKeys = mutableListOf<GlideKey>()
        for (ch in word.lowercase()) {
            val codes = StatisticalGlideTypingClassifier.resolveKeyCodesForChar(ch, keyMap)
            for (code in codes) {
                val k = keyMap[code] ?: continue
                if (targetKeys.lastOrNull()?.code != k.code) {
                    targetKeys.add(k)
                }
            }
        }
        if (targetKeys.size < 2) return emptyList()

        // 1. Add realistic finger landing/waypoint offset
        val waypoints = targetKeys.mapIndexed { idx, k ->
            val isEnd = idx == 0 || idx == targetKeys.lastIndex
            val sigmaX = keyW * jitterScale * if (isEnd) 0.24f else 0.36f
            val sigmaY = keyH * jitterScale * if (isEnd) 0.24f else 0.36f
            GlideTypingGesture.Detector.Position(
                x = (k.centerX + rng.nextGaussian() * sigmaX).coerceIn(0f, keyboardWidth),
                y = (k.centerY + rng.nextGaussian() * sigmaY).coerceIn(0f, keyboardHeight),
            )
        }.toMutableList()

        // 2. Subtle 12% corner-cutting toward neighbors on intermediate vertices
        if (waypoints.size >= 3) {
            val orig = waypoints.toList()
            for (i in 1 until orig.lastIndex) {
                val midX = 0.5f * (orig[i - 1].x + orig[i + 1].x)
                val midY = 0.5f * (orig[i - 1].y + orig[i + 1].y)
                waypoints[i] = GlideTypingGesture.Detector.Position(
                    x = orig[i].x * 0.88f + midX * 0.12f,
                    y = orig[i].y * 0.88f + midY * 0.12f,
                )
            }
        }

        // 3. Evaluate centripetal-ish Catmull-Rom spline through waypoints
        val samples = mutableListOf<GlideTypingGesture.Detector.Position>()
        val n = waypoints.size
        for (i in 0 until n - 1) {
            val p0 = waypoints[(i - 1).coerceAtLeast(0)]
            val p1 = waypoints[i]
            val p2 = waypoints[i + 1]
            val p3 = waypoints[(i + 2).coerceAtMost(n - 1)]
            val steps = 8
            for (s in 0 until steps) {
                val t = s / steps.toFloat()
                val t2 = t * t
                val t3 = t2 * t
                val x = 0.5f * (
                    (2f * p1.x) +
                        (-p0.x + p2.x) * t +
                        (2f * p0.x - 5f * p1.x + 4f * p2.x - p3.x) * t2 +
                        (-p0.x + 3f * p1.x - 3f * p2.x + p3.x) * t3
                    )
                val y = 0.5f * (
                    (2f * p1.y) +
                        (-p0.y + p2.y) * t +
                        (2f * p0.y - 5f * p1.y + 4f * p2.y - p3.y) * t2 +
                        (-p0.y + 3f * p1.y - 3f * p2.y + p3.y) * t3
                    )
                samples.add(
                    GlideTypingGesture.Detector.Position(
                        x = x.coerceIn(0f, keyboardWidth),
                        y = y.coerceIn(0f, keyboardHeight),
                    )
                )
            }
        }
        samples.add(waypoints.last())
        return samples
    }

    val commonWords = listOf(
        // Short common words (2-3 chars)
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "day", "get", "has", "him", "his",
        "how", "man", "new", "now", "old", "see", "two", "way", "who", "did",
        "in", "on", "to", "it", "is", "of", "at", "by", "we", "he", "be", "so", "no", "go", "up", "my",
        // Everyday medium words & confusables
        "this", "that", "with", "have", "from", "they", "will", "what", "when", "make",
        "like", "time", "just", "know", "take", "into", "year", "your", "good", "some",
        "could", "them", "other", "than", "then", "look", "only", "come", "over", "think",
        "also", "back", "after", "work", "first", "well", "even", "want", "because", "these",
        "give", "most", "there", "their", "where", "which", "would", "about", "right", "still",
        "should", "world", "thing", "people", "going", "really", "before", "little", "always", "never",
        "hello", "help", "please", "thanks", "great", "night", "morning", "today", "tomorrow", "friend",
        "phone", "keyboard", "typing", "swipe", "glide", "message", "coffee", "water", "music", "video",
        "house", "place", "start", "point", "group", "number", "system", "change", "school", "family",
        // Double-letter & longer words
        "letter", "better", "matter", "pretty", "happy", "sorry", "funny", "sleep", "green", "street",
        "different", "important", "something", "everything", "sometimes", "remember", "together", "possible",
        "question", "problem", "between", "through", "without", "another", "around", "already", "nothing",
        // Contractions
        "don't", "can't", "won't", "I'm", "I'll", "I've", "it's", "that's", "didn't", "doesn't",
    )

    val rareAndCustomWords = listOf(
        "Kellen", "quartz", "wizard", "pixel", "fjord", "zephyr", "galaxy", "oxygen",
        "penguin", "whisper", "blanket", "quantum", "dolphin", "compass", "eclipse",
    )

    test("Measure realistic swipe accuracy against full 50k English dictionary") {
        val serializer = MapSerializer(String.serializer(), Int.serializer())
        val raw = File("src/main/assets/ime/dict/data.json").readText()
        val dict = LinkedHashMap(Json.decodeFromString(serializer, raw)).apply {
            put("Kellen", 220)
        }
        val wordList = dict.keys.toList()

        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { wordList },
            frequencyProvider = { _, w -> (dict[w] ?: 0) / 255.0 },
        )
        classifier.setLayout(qwertyLayout, Subtype.PRESET_ENGLISH)

        val rng = Random(42)
        val jitterLevels = listOf(0.5f, 1.0f, 1.35f)
        var total = 0
        var top1 = 0
        var top3 = 0
        var top5 = 0
        val misses = mutableListOf<String>()

        val startNs = System.nanoTime()
        for (word in commonWords) {
            for (jitter in jitterLevels) {
                val pts = generateRealisticSwipe(qwertyLayout, word, rng, jitterScale = jitter)
                if (pts.size < 2) continue

                classifier.clear()
                for (i in pts.indices) {
                    classifier.addGesturePoint(pts[i], force = i == pts.lastIndex)
                }
                val cands = classifier.getSuggestions(8, true)
                total++
                val targetLower = word.lowercase()
                val idx = cands.indexOfFirst { it.lowercase() == targetLower }
                if (idx == 0) top1++
                if (idx in 0..2) top3++
                if (idx in 0..4) top5++
                if (idx != 0 && misses.size < 20) {
                    misses.add("$word(j=$jitter) -> ${cands.take(3)}")
                }
            }
        }
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0

        // Rare & custom words at clean/moderate jitter
        var rareTotal = 0
        var rareTop1 = 0
        var rareTop3 = 0
        val rareMisses = mutableListOf<String>()
        for (word in rareAndCustomWords) {
            for (jitter in listOf(0.5f, 0.9f)) {
                val pts = generateRealisticSwipe(qwertyLayout, word, rng, jitterScale = jitter)
                if (pts.size < 2) continue
                classifier.clear()
                for (i in pts.indices) {
                    classifier.addGesturePoint(pts[i], force = i == pts.lastIndex)
                }
                val cands = classifier.getSuggestions(8, true)
                rareTotal++
                val idx = cands.indexOfFirst { it.equals(word, ignoreCase = true) }
                if (idx == 0) rareTop1++
                if (idx in 0..2) rareTop3++
                if (idx != 0) rareMisses.add("$word(j=$jitter) -> ${cands.take(3)}")
            }
        }

        val top1Pct = 100.0 * top1 / total
        val top3Pct = 100.0 * top3 / total
        val top5Pct = 100.0 * top5 / total
        val rareTop1Pct = 100.0 * rareTop1 / rareTotal
        val rareTop3Pct = 100.0 * rareTop3 / rareTotal

        println(
            "GLIDE BENCHMARK COMMON ($total swipes): Top-1=%.1f%% (%d/%d), Top-3=%.1f%%, Top-5=%.1f%%, avg=%.2f ms/swipe"
                .format(top1Pct, top1, total, top3Pct, top5Pct, elapsedMs / total)
        )
        println(
            "GLIDE BENCHMARK RARE ($rareTotal swipes): Top-1=%.1f%% (%d/%d), Top-3=%.1f%% | misses=%s"
                .format(rareTop1Pct, rareTop1, rareTotal, rareTop3Pct, rareMisses.take(6))
        )
        println("Sample common misses: ${misses.take(15).joinToString(" | ")}")
        top1Pct shouldBeGreaterThanOrEqual 85.0
        top3Pct shouldBeGreaterThanOrEqual 93.0
        rareTop1Pct shouldBeGreaterThanOrEqual 85.0
    }

    test("Measure realistic swipe accuracy against full 50k Spanish and French dictionaries") {
        val serializer = MapSerializer(String.serializer(), Int.serializer())
        val spanishLayout = buildLayout(listOf("qwertyuiop", "asdfghjklñ", "zxcvbnm"))
        val azertyLayout = buildLayout(listOf("azertyuiop", "qsdfghjklm", "wxcvbn"))

        val esDict = Json.decodeFromString(serializer, File("src/main/assets/ime/dict/es.json").readText())
        val esClassifier = StatisticalGlideTypingClassifier(
            wordProvider = { esDict.keys.toList() },
            frequencyProvider = { _, w -> (esDict[w] ?: 0) / 255.0 },
        ).apply { setLayout(spanishLayout, Subtype.PRESET_SPANISH) }

        val esWords = listOf(
            "que", "para", "como", "pero", "todo", "esta", "bien", "tiempo", "porque", "cuando",
            "mañana", "niño", "español", "corazón", "también", "hola", "gracias", "buenos", "siempre", "noche",
        )
        val rng = Random(123)
        var esTop1 = 0
        var esTop3 = 0
        var esTotal = 0
        val esMisses = mutableListOf<String>()
        for (w in esWords) {
            for (jitter in listOf(0.5f, 1.0f)) {
                val pts = generateRealisticSwipe(spanishLayout, w, rng, jitterScale = jitter)
                esClassifier.clear()
                for (i in pts.indices) esClassifier.addGesturePoint(pts[i], force = i == pts.lastIndex)
                val cands = esClassifier.getSuggestions(8, true)
                esTotal++
                val idx = cands.indexOfFirst { it.equals(w, ignoreCase = true) }
                if (idx == 0) esTop1++
                if (idx in 0..2) esTop3++
                if (idx != 0) esMisses.add("$w(j=$jitter) -> ${cands.take(3)}")
            }
        }
        val esTop1Pct = 100.0 * esTop1 / esTotal
        val esTop3Pct = 100.0 * esTop3 / esTotal
        println("GLIDE BENCHMARK ES ($esTotal swipes): Top-1=%.1f%%, Top-3=%.1f%% | misses=%s".format(esTop1Pct, esTop3Pct, esMisses))

        val frDict = Json.decodeFromString(serializer, File("src/main/assets/ime/dict/fr.json").readText())
        val frClassifier = StatisticalGlideTypingClassifier(
            wordProvider = { frDict.keys.toList() },
            frequencyProvider = { _, w -> (frDict[w] ?: 0) / 255.0 },
        ).apply { setLayout(azertyLayout, Subtype.PRESET_FRENCH) }

        val frWords = listOf(
            "pour", "avec", "dans", "tout", "mais", "bien", "temps", "comme", "toujours", "merci",
            "bonjour", "français", "cœur", "œuvre", "être", "déjà", "aujourd'hui", "maison", "demain", "beaucoup",
        )
        var frTop1 = 0
        var frTop3 = 0
        var frTotal = 0
        val frMisses = mutableListOf<String>()
        for (w in frWords) {
            for (jitter in listOf(0.5f, 1.0f)) {
                val pts = generateRealisticSwipe(azertyLayout, w, rng, jitterScale = jitter)
                frClassifier.clear()
                for (i in pts.indices) frClassifier.addGesturePoint(pts[i], force = i == pts.lastIndex)
                val cands = frClassifier.getSuggestions(8, true)
                frTotal++
                val idx = cands.indexOfFirst { it.equals(w, ignoreCase = true) }
                if (idx == 0) frTop1++
                if (idx in 0..2) frTop3++
                if (idx != 0) frMisses.add("$w(j=$jitter) -> ${cands.take(3)}")
            }
        }
        val frTop1Pct = 100.0 * frTop1 / frTotal
        val frTop3Pct = 100.0 * frTop3 / frTotal
        println("GLIDE BENCHMARK FR ($frTotal swipes): Top-1=%.1f%%, Top-3=%.1f%% | misses=%s".format(frTop1Pct, frTop3Pct, frMisses))

        esTop1Pct shouldBeGreaterThanOrEqual 80.0
        frTop1Pct shouldBeGreaterThanOrEqual 80.0
    }

    test("Bundled bigram and trigram context improves sentence-level glide accuracy without hijacking distinct words") {
        val serializer = MapSerializer(String.serializer(), Int.serializer())
        val dict = Json.decodeFromString(serializer, File("src/main/assets/ime/dict/data.json").readText())
        val wordList = dict.keys.toList()
        val bundled = File("src/main/assets/ime/dict/en_ngrams.txt").bufferedReader().use {
            dev.patrickgold.florisboard.ime.nlp.latin.BundledNgramModel.parse(it)
        }
        val lm = dev.patrickgold.florisboard.ime.nlp.latin.PersonalLanguageModel(
            lang = "en",
            locale = java.util.Locale.ENGLISH,
        ).apply {
            bundledModel = bundled
        }

        val noLmClassifier = StatisticalGlideTypingClassifier(
            wordProvider = { wordList },
            frequencyProvider = { _, w -> (dict[w] ?: 0) / 255.0 },
        ).apply { setLayout(qwertyLayout, Subtype.PRESET_ENGLISH) }

        val lmClassifier = StatisticalGlideTypingClassifier(
            wordProvider = { wordList },
            frequencyProvider = { _, w -> (dict[w] ?: 0) / 255.0 },
            trigramContextBoostProvider = { _, pp, p, w -> lm.getContextBoost(p, w, pp) },
        ).apply { setLayout(qwertyLayout, Subtype.PRESET_ENGLISH) }

        val sentences = listOf(
            "I will be there in a few minutes",
            "I am on my way home right now",
            "let me know if you need more than one",
            "I think we are going to make sure it works",
            "he had a great time with our friends last night",
            "thank you so much for your help this morning",
            "happy birthday and see you tomorrow at the coffee shop",
            "I don't know where my credit card is right now",
            "looking forward to talking to you next week",
            "this is better than what we had before",
            // Deliberately unexpected/unusual endings to ensure n-grams don't hallucinate
            "I love dogs and pizza on my desk",
            "thank you purple wizard for the shiny kayak",
        )

        val rng = Random(77)
        var total = 0
        var baseTop1 = 0
        var lmTop1 = 0
        var baseTop3 = 0
        var lmTop3 = 0
        val fixedByLm = mutableListOf<String>()
        val brokenByLm = mutableListOf<String>()

        for (sentence in sentences) {
            val tokens = sentence.split(" ")
            for (jitter in listOf(0.75f, 1.15f)) {
                for (i in tokens.indices) {
                    val word = tokens[i]
                    if (word.length < 2) continue
                    val prev = tokens.getOrNull(i - 1)
                    val prevPrev = tokens.getOrNull(i - 2)
                    val pts = generateRealisticSwipe(qwertyLayout, word, rng, jitterScale = jitter)
                    if (pts.size < 2) continue

                    noLmClassifier.clear()
                    lmClassifier.clear()
                    for (p in pts.indices) {
                        val isLast = p == pts.lastIndex
                        noLmClassifier.addGesturePoint(pts[p], force = isLast)
                        lmClassifier.addGesturePoint(pts[p], force = isLast)
                    }
                    val baseCands = noLmClassifier.getSuggestions(8, true)
                    val lmCands = lmClassifier.getSuggestions(8, true, previousWord = prev, prevPrevWord = prevPrev)

                    total++
                    val baseIdx = baseCands.indexOfFirst { it.equals(word, ignoreCase = true) }
                    val lmIdx = lmCands.indexOfFirst { it.equals(word, ignoreCase = true) }
                    if (baseIdx == 0) baseTop1++
                    if (lmIdx == 0) lmTop1++
                    if (baseIdx in 0..2) baseTop3++
                    if (lmIdx in 0..2) lmTop3++
                    if (baseIdx != 0 && lmIdx == 0) fixedByLm.add("${prevPrev.orEmpty()} ${prev.orEmpty()} [$word](was ${baseCands.firstOrNull()})")
                    if (baseIdx == 0 && lmIdx != 0) brokenByLm.add("${prevPrev.orEmpty()} ${prev.orEmpty()} [$word](now ${lmCands.firstOrNull()})")
                }
            }
        }

        val basePct = 100.0 * baseTop1 / total
        val lmPct = 100.0 * lmTop1 / total
        val baseTop3Pct = 100.0 * baseTop3 / total
        val lmTop3Pct = 100.0 * lmTop3 / total
        println("SENTENCE BENCHMARK ($total swipes): NoLM=%.1f%%/%.1f%% -> WithNgram=%.1f%%/%.1f%%".format(basePct, baseTop3Pct, lmPct, lmTop3Pct))
        println("  Fixed by n-grams (${fixedByLm.size}): ${fixedByLm.take(15)}")
        println("  Broken by n-grams (${brokenByLm.size}): ${brokenByLm.take(15)}")

        lmPct shouldBeGreaterThanOrEqual basePct
    }
})
