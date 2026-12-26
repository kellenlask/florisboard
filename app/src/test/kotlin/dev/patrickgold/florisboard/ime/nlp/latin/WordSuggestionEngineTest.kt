package dev.patrickgold.florisboard.ime.nlp.latin

import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.collections.shouldContain
import io.kotest.matchers.shouldBe
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import java.io.File
import java.util.Locale

class WordSuggestionEngineTest : FunSpec({
    val serializer = MapSerializer(String.serializer(), Int.serializer())

    fun loadEngine(assetName: String, locale: Locale): WordSuggestionEngine {
        val raw = File("src/main/assets/ime/dict/$assetName").readText()
        val map = Json.decodeFromString(serializer, raw)
        return WordSuggestionEngine(map, locale)
    }

    test("English dictionary suggests corrections for common typos, contractions, and prefixes") {
        val engine = loadEngine("data.json", Locale.ENGLISH)

        // Transpositions
        engine.suggest("teh", 5).first().word shouldBe "the"
        engine.suggest("becuase", 5).first().word shouldBe "because"
        engine.suggest("recieve", 5).first().word shouldBe "receive"
        engine.suggest("freind", 5).first().word shouldBe "friend"

        // Adjacent-key substitutions
        engine.suggest("tge", 5).first().word shouldBe "the"
        engine.suggest("helpo", 5).first().word shouldBe "hello"
        engine.suggest("gppd", 5).first().word shouldBe "good"

        // Omissions & classic misspellings
        engine.suggest("wrld", 5).map { it.word } shouldContain "world"
        engine.suggest("definately", 5).first().word shouldBe "definitely"
        engine.suggest("seperate", 5).first().word shouldBe "separate"

        // Contractions via folded exact match
        engine.suggest("dont", 5).first().word shouldBe "don't"
        engine.suggest("cant", 5).first().word shouldBe "can't"
        engine.suggest("i", 5).first().word shouldBe "I"
        engine.suggest("im", 5).first().word shouldBe "I'm"
        engine.suggest("i'll", 5).first().word shouldBe "I'll"
        engine.suggest("ill", 5).map { it.word } shouldContain "I'll"
        engine.suggest("ive", 5).first().word shouldBe "I've"
        engine.suggest("id", 5).map { it.word } shouldContain "I'd"

        // Valid prefixes still return completions, and capitalized normal words aren't suggested back as lowercase
        engine.suggest("keyb", 5).map { it.word } shouldContain "keyboard"
        engine.suggest("The", 5).none { it.word.equals("the", ignoreCase = true) } shouldBe true
    }

    test("Spanish dictionary suggests accented words and typo corrections") {
        val engine = loadEngine("es.json", Locale.forLanguageTag("es"))

        engine.suggest("manana", 5).first().word shouldBe "mañana"
        engine.suggest("espanol", 5).first().word shouldBe "español"
        engine.suggest("tambien", 5).first().word shouldBe "también"
        engine.suggest("gracais", 5).first().word shouldBe "gracias"
    }

    test("French dictionary suggests diacritics, ligatures, and AZERTY typo corrections") {
        val engine = loadEngine("fr.json", Locale.FRENCH)

        engine.suggest("francais", 5, layoutId = "azerty").first().word shouldBe "français"
        engine.suggest("coeur", 5, layoutId = "azerty").first().word shouldBe "cœur"
        engine.suggest("etre", 5, layoutId = "azerty").first().word shouldBe "être"
        engine.suggest("bonjuor", 5, layoutId = "azerty").first().word shouldBe "bonjour"
    }

    test("Custom user-added words are recognized, completed, and corrected with preserved casing") {
        val raw = File("src/main/assets/ime/dict/data.json").readText()
        val baseMap = Json.decodeFromString(serializer, raw)
        val baseEngine = WordSuggestionEngine(baseMap, Locale.ENGLISH)

        baseEngine.containsExact("Kellen") shouldBe false

        val withUserWord = LinkedHashMap(baseMap).apply { put("Kellen", 220) }
        val updatedEngine = WordSuggestionEngine(withUserWord, Locale.ENGLISH)

        updatedEngine.containsExact("Kellen") shouldBe true
        updatedEngine.containsExact("kellen") shouldBe true
        updatedEngine.suggest("kell", 5).first().word shouldBe "Kellen"
        updatedEngine.suggest("kelen", 5).map { it.word } shouldContain "Kellen"
    }

    test("Proper nouns have canonical capitalization only and demoted acronyms remain tap-suggestible") {
        val raw = File("src/main/assets/ime/dict/data.json").readText()
        val dict = Json.decodeFromString(serializer, raw)
        val engine = WordSuggestionEngine(dict, Locale.ENGLISH)

        // Proper nouns exist only in capitalized form (no duplicate lowercase entries)
        dict.containsKey("Mississippi") shouldBe true
        dict.containsKey("mississippi") shouldBe false
        dict.containsKey("Monday") shouldBe true
        dict.containsKey("monday") shouldBe false
        dict.containsKey("January") shouldBe true
        dict.containsKey("january") shouldBe false
        dict.containsKey("English") shouldBe true
        dict.containsKey("english") shouldBe false

        // Ambiguous common/proper words stay lowercase
        dict.containsKey("may") shouldBe true
        dict.containsKey("apple") shouldBe true

        // Typing lowercase proper noun or acronym suggests canonical capitalized form
        engine.suggest("mississippi", 5).first().word shouldBe "Mississippi"
        engine.suggest("monday", 5).first().word shouldBe "Monday"
        engine.suggest("pdf", 5).first().word shouldBe "PDF"
        engine.suggest("abs", 5).first().word shouldBe "ABS"

        // Zero case duplicates anywhere in data.json
        val lowerSet = HashSet<String>(dict.size * 2)
        for (w in dict.keys) {
            lowerSet.add(w.lowercase(Locale.ENGLISH)) shouldBe true
        }
    }

    test("Tap suggestion and typo correction latency stays well under real-time frame budget") {
        val engine = loadEngine("data.json", Locale.ENGLISH)
        val queries = listOf(
            "t", "th", "the", "teh", "becuase", "recieve", "freind", "helpo", "gppd",
            "wrld", "definately", "seperate", "keyb", "keyboar", "mississippi", "dont",
            "cant", "im", "pdf", "somethin", "tomorow", "question", "importnt", "remembe",
        )
        // Warmup
        for (q in queries) engine.suggest(q, 8)
        val iterations = 10
        val startNs = System.nanoTime()
        for (iter in 0 until iterations) {
            for (q in queries) {
                engine.suggest(q, 8)
            }
        }
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        val avgMs = elapsedMs / (queries.size * iterations)
        println("TAP SUGGESTION BENCHMARK (${queries.size * iterations} queries): avg=${"%.2f".format(avgMs)} ms/keystroke")
        (avgMs < 5.0) shouldBe true
    }
})
