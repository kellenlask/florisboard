/*
 * Copyright (C) 2022-2026 The FlorisBoard Contributors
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

import android.content.Context
import dev.patrickgold.florisboard.appContext
import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.dictionary.DictionaryManager
import dev.patrickgold.florisboard.ime.nlp.SpellingProvider
import dev.patrickgold.florisboard.ime.nlp.SpellingResult
import dev.patrickgold.florisboard.ime.nlp.SuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.SuggestionProvider
import dev.patrickgold.florisboard.ime.nlp.WordSuggestionCandidate
import dev.patrickgold.florisboard.lib.devtools.flogDebug
import dev.patrickgold.florisboard.lib.devtools.flogError
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import org.florisboard.lib.android.readText
import org.florisboard.lib.kotlin.guardedByLock
import org.florisboard.lib.kotlin.tryOrNull
import org.k3lp.runtime.K3Content

class LatinLanguageProvider(context: Context) : SpellingProvider, SuggestionProvider {
    companion object {
        // Default user ID used for all subtypes, unless otherwise specified.
        const val ProviderId = "org.florisboard.nlp.providers.latin"

        private fun dictAssetPathForLanguage(language: String): String {
            return when (language.lowercase()) {
                "es" -> "ime/dict/es.json"
                "fr" -> "ime/dict/fr.json"
                else -> "ime/dict/data.json"
            }
        }
    }

    private val appContext by context.appContext()

    private val wordDataByLanguage = guardedByLock { mutableMapOf<String, LinkedHashMap<String, Int>>() }
    private val wordListByLanguage = guardedByLock { mutableMapOf<String, List<String>>() }
    private val wordDataSerializer = MapSerializer(String.serializer(), Int.serializer())

    override val providerId = ProviderId

    override suspend fun create() {
        // Initialize provider state
    }

    private suspend fun ensureLanguageLoaded(subtype: Subtype): LinkedHashMap<String, Int> {
        val lang = subtype.primaryLocale.language.lowercase().let {
            if (it == "es" || it == "fr") it else "en"
        }
        wordDataByLanguage.withLock { byLang ->
            byLang[lang]?.let { return it }
        }
        return withContext(Dispatchers.IO) {
            val loadedMap = LinkedHashMap<String, Int>(60000)
            try {
                val assetPath = dictAssetPathForLanguage(lang)
                val rawData = appContext.assets.readText(assetPath)
                val jsonData = Json.decodeFromString(wordDataSerializer, rawData)
                loadedMap.putAll(jsonData)
            } catch (e: Exception) {
                flogError { "Failed to load dictionary for language '$lang': $e" }
            }

            // Merge user dictionary entries (both language-specific and all-languages)
            tryOrNull {
                val dictManager = DictionaryManager.default()
                dictManager.loadUserDictionariesIfNecessary()
                val localesToQuery = listOf(subtype.primaryLocale, null)
                for (loc in localesToQuery) {
                    dictManager.florisUserDictionaryDao()?.queryAll(loc)?.forEach { entry ->
                        if (entry.word.isNotBlank()) {
                            loadedMap[entry.word] = maxOf(loadedMap[entry.word] ?: 0, entry.freq.coerceIn(1, 255))
                        }
                    }
                    dictManager.systemUserDictionaryDao()?.queryAll(loc)?.forEach { entry ->
                        if (entry.word.isNotBlank()) {
                            loadedMap[entry.word] = maxOf(loadedMap[entry.word] ?: 0, entry.freq.coerceIn(1, 255))
                        }
                    }
                }
            }

            val wordList = loadedMap.keys.toList()
            wordDataByLanguage.withLock { byLang ->
                byLang[lang] = loadedMap
            }
            wordListByLanguage.withLock { lists ->
                lists[lang] = wordList
            }
            loadedMap
        }
    }

    override suspend fun preload(subtype: Subtype) = withContext(Dispatchers.IO) {
        ensureLanguageLoaded(subtype)
        Unit
    }

    override suspend fun spell(
        subtype: Subtype,
        word: String,
        precedingWords: List<String>,
        followingWords: List<String>,
        maxSuggestionCount: Int,
        allowPossiblyOffensive: Boolean,
        isPrivateSession: Boolean,
    ): SpellingResult {
        val dict = ensureLanguageLoaded(subtype)
        val lower = word.lowercase(subtype.primaryLocale.base)
        if (dict.containsKey(word) || dict.containsKey(lower)) {
            return SpellingResult.validWord()
        }
        val inUserDict = tryOrNull {
            DictionaryManager.default().spell(word, subtype.primaryLocale)
        } ?: false
        if (inUserDict) {
            return SpellingResult.validWord()
        }
        return SpellingResult.validWord()
    }

    override suspend fun suggest(
        subtype: Subtype,
        content: K3Content,
        maxCandidateCount: Int,
        allowPossiblyOffensive: Boolean,
        isPrivateSession: Boolean,
    ): List<SuggestionCandidate> {
        val composingWord = content.compositionText?.trim() ?: return emptyList()
        if (composingWord.isEmpty()) return emptyList()

        val dict = ensureLanguageLoaded(subtype)
        val locale = subtype.primaryLocale.base
        val lowerPrefix = composingWord.lowercase(locale)
        val isTitleCase = composingWord.first().isUpperCase() &&
            (composingWord.length == 1 || composingWord.drop(1).all { it.isLowerCase() })
        val isAllCaps = composingWord.length > 1 && composingWord.all { it.isUpperCase() }

        val userCandidates = tryOrNull {
            DictionaryManager.default().queryUserDictionary(composingWord, subtype.primaryLocale)
        } ?: emptyList()

        val matched = ArrayList<Pair<String, Int>>(maxCandidateCount * 2)
        for ((w, freq) in dict) {
            if (w.lowercase(locale).startsWith(lowerPrefix)) {
                matched.add(w to freq)
                // Because dict is ordered by descending frequency, once we have enough high-frequency prefix matches we can stop early
                if (matched.size >= maxCandidateCount * 2) break
            }
        }
        matched.sortByDescending { it.second }

        return buildList {
            val seen = HashSet<String>()
            for (uc in userCandidates) {
                if (size >= maxCandidateCount) break
                val textStr = uc.text.toString()
                if (seen.add(textStr.lowercase(locale))) {
                    add(uc)
                }
            }
            for ((w, freq) in matched) {
                if (size >= maxCandidateCount) break
                if (!seen.add(w.lowercase(locale))) continue
                val formatted = when {
                    isAllCaps -> w.uppercase(locale)
                    isTitleCase -> w.replaceFirstChar { if (it.isLowerCase()) it.titlecase(locale) else it.toString() }
                    else -> w
                }
                add(
                    WordSuggestionCandidate(
                        text = formatted,
                        confidence = freq / 255.0,
                        isEligibleForAutoCommit = false,
                        sourceProvider = this@LatinLanguageProvider,
                    )
                )
            }
        }
    }

    override suspend fun notifySuggestionAccepted(subtype: Subtype, candidate: SuggestionCandidate) {
        flogDebug { candidate.toString() }
    }

    override suspend fun notifySuggestionReverted(subtype: Subtype, candidate: SuggestionCandidate) {
        flogDebug { candidate.toString() }
    }

    override suspend fun removeSuggestion(subtype: Subtype, candidate: SuggestionCandidate): Boolean {
        flogDebug { candidate.toString() }
        return false
    }

    override suspend fun getListOfWords(subtype: Subtype): List<String> {
        val lang = subtype.primaryLocale.language.lowercase().let {
            if (it == "es" || it == "fr") it else "en"
        }
        wordListByLanguage.withLock { lists ->
            lists[lang]?.let { return it }
        }
        ensureLanguageLoaded(subtype)
        return wordListByLanguage.withLock { lists ->
            lists[lang] ?: emptyList()
        }
    }

    override suspend fun getFrequencyForWord(subtype: Subtype, word: String): Double {
        val dict = ensureLanguageLoaded(subtype)
        return dict.getOrDefault(word, 0) / 255.0
    }

    override suspend fun destroy() {
        wordDataByLanguage.withLock { it.clear() }
        wordListByLanguage.withLock { it.clear() }
    }
}
