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
})
