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
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.appContext
import dev.patrickgold.florisboard.glideTypingManager
import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.dictionary.DictionaryManager
import dev.patrickgold.florisboard.ime.dictionary.UserDictionaryEntry
import dev.patrickgold.florisboard.ime.nlp.AbArm
import dev.patrickgold.florisboard.ime.nlp.AddWordSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.BenchmarkSummary
import dev.patrickgold.florisboard.ime.nlp.InferenceDiagnostics
import dev.patrickgold.florisboard.ime.nlp.ScoredCandidateTrace
import dev.patrickgold.florisboard.ime.nlp.ShadowAbEntry
import dev.patrickgold.florisboard.ime.nlp.SpellingProvider
import dev.patrickgold.florisboard.ime.nlp.SpellingResult
import dev.patrickgold.florisboard.ime.nlp.SuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.SuggestionProvider
import dev.patrickgold.florisboard.ime.nlp.TapQueryTrace
import dev.patrickgold.florisboard.ime.nlp.WordSuggestionCandidate
import dev.patrickgold.florisboard.lib.devtools.flogDebug
import dev.patrickgold.florisboard.lib.devtools.flogError
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import org.florisboard.lib.android.readText
import org.florisboard.lib.kotlin.guardedByLock
import org.florisboard.lib.kotlin.tryOrNull
import org.k3lp.runtime.K3Content
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ThreadLocalRandom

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

        private fun ngramAssetPathForLanguage(language: String): String? {
            return when (language.lowercase()) {
                "en" -> "ime/dict/en_ngrams.txt"
                else -> null
            }
        }
    }

    private val appContext by context.appContext()
    private val glideTypingManager by context.glideTypingManager()
    private val prefs by FlorisPreferenceStore
    private val ioScope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val llmPredictor = LlmPredictor(context.applicationContext)

    val llmStatusFlow: StateFlow<LlmStatus>
        get() = llmPredictor.statusFlow

    val activeLlmModelLabel: String
        get() = llmPredictor.currentModelLabel

    private val wordDataByLanguage = guardedByLock { mutableMapOf<String, LinkedHashMap<String, Int>>() }
    private val wordListByLanguage = guardedByLock { mutableMapOf<String, List<String>>() }
    private val engineByLanguage = guardedByLock { mutableMapOf<String, WordSuggestionEngine>() }
    private val localeByLanguage = guardedByLock { mutableMapOf<String, Locale>() }
    private val wordFreqSnapshotByLanguage = ConcurrentHashMap<String, Map<String, Int>>()
    private val engineSnapshotByLanguage = ConcurrentHashMap<String, WordSuggestionEngine>()
    private val shortcutsByLanguage = ConcurrentHashMap<String, Map<String, List<Pair<String, Int>>>>()
    @Volatile
    private var cachedNextLetterKey: String? = null
    @Volatile
    private var cachedNextLetterWeights: FloatArray? = null
    private val personalModelByLanguage = ConcurrentHashMap<String, PersonalLanguageModel>()
    private val saveJobsByLanguage = ConcurrentHashMap<String, Job>()
    @Volatile
    private var cachedSuppressedWords: Set<String>? = null
    private val wordDataSerializer = MapSerializer(String.serializer(), Int.serializer())

    private fun langCodeFor(subtype: Subtype): String {
        return subtype.primaryLocale.language.lowercase().let {
            if (it == "es" || it == "fr") it else "en"
        }
    }

    private fun getOrCreatePersonalModel(lang: String, locale: Locale): PersonalLanguageModel {
        return personalModelByLanguage.computeIfAbsent(lang) {
            val file = File(File(appContext.filesDir, "personal_lm"), "$lang.json")
            PersonalLanguageModel(lang = lang, locale = locale, storageFile = file)
        }
    }

    private fun schedulePersonalModelSave(lang: String, model: PersonalLanguageModel) {
        saveJobsByLanguage[lang]?.cancel()
        saveJobsByLanguage[lang] = ioScope.launch {
            delay(1500)
            model.saveToDiskIfDirty()
        }
    }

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
            val caseIndex = HashMap<String, String>(60000)
            val locale = subtype.primaryLocale.base
            val suppressed = getSuppressedWordsSet()
            try {
                val assetPath = dictAssetPathForLanguage(lang)
                val rawData = appContext.assets.readText(assetPath)
                val jsonData = Json.decodeFromString(wordDataSerializer, rawData)
                for ((w, freq) in jsonData) {
                    val lower = w.lowercase(locale)
                    if (!suppressed.contains(lower)) {
                        val existingKey = caseIndex[lower]
                        if (existingKey != null) {
                            val existingFreq = loadedMap[existingKey] ?: 0
                            if (freq > existingFreq) {
                                loadedMap.remove(existingKey)
                                loadedMap[w] = freq
                                caseIndex[lower] = w
                            }
                        } else {
                            loadedMap[w] = freq
                            caseIndex[lower] = w
                        }
                    }
                }
            } catch (e: Exception) {
                flogError { "Failed to load dictionary for language '$lang': $e" }
            }

            val personalModel = getOrCreatePersonalModel(lang, locale)
            // Load bundled bigram/trigram asset if available for this language
            ngramAssetPathForLanguage(lang)?.let { ngramPath ->
                if (personalModel.bundledModel.isEmpty) {
                    try {
                        appContext.assets.open(ngramPath).bufferedReader().use { reader ->
                            personalModel.bundledModel = BundledNgramModel.parse(reader)
                        }
                    } catch (e: Exception) {
                        flogError { "Failed to load bundled n-grams for language '$lang': $e" }
                    }
                }
            }
            val shortcutsMap = HashMap<String, MutableList<Pair<String, Int>>>()
            fun upsertUserWord(rawWord: String, rawFreq: Int, rawShortcut: String? = null) {
                val w = rawWord.trim()
                if (w.isEmpty()) return
                val lower = w.lowercase(locale)
                if (suppressed.contains(lower)) return
                val clampedFreq = rawFreq.coerceIn(1, 255)
                val existingKey = caseIndex[lower]
                val existingFreq = if (existingKey != null) loadedMap.remove(existingKey) ?: 0 else 0
                loadedMap[w] = maxOf(existingFreq, clampedFreq)
                caseIndex[lower] = w
                personalModel.rememberDisplayCase(w)
                val shortcut = rawShortcut?.trim()
                if (!shortcut.isNullOrEmpty()) {
                    shortcutsMap.getOrPut(shortcut) { ArrayList(2) }.add(w to clampedFreq)
                }
            }
            // Merge user dictionary entries (both language-specific and all-languages),
            // letting user casing override any bundled case-variant entry.
            tryOrNull {
                val dictManager = DictionaryManager.default()
                dictManager.loadUserDictionariesIfNecessary()
                val localesToQuery = listOf(subtype.primaryLocale, null)
                for (loc in localesToQuery) {
                    dictManager.florisUserDictionaryDao()?.queryAll(loc)?.forEach { entry ->
                        upsertUserWord(entry.word, entry.freq, entry.shortcut)
                    }
                    dictManager.systemUserDictionaryDao()?.queryAll(loc)?.forEach { entry ->
                        upsertUserWord(entry.word, entry.freq, entry.shortcut)
                    }
                }
            }

            val wordList = loadedMap.keys.toList()
            val freqSnapshot = HashMap<String, Int>(loadedMap)
            val engine = WordSuggestionEngine(loadedMap, locale)
            wordDataByLanguage.withLock { byLang ->
                byLang[lang] = loadedMap
            }
            wordListByLanguage.withLock { lists ->
                lists[lang] = wordList
            }
            engineByLanguage.withLock { engines ->
                engines[lang] = engine
            }
            localeByLanguage.withLock { locales ->
                locales[lang] = locale
            }
            wordFreqSnapshotByLanguage[lang] = freqSnapshot
            engineSnapshotByLanguage[lang] = engine
            cachedNextLetterKey = null
            shortcutsByLanguage[lang] = shortcutsMap
            loadedMap
        }
    }

    override suspend fun preload(subtype: Subtype) = withContext(Dispatchers.IO) {
        ensureLanguageLoaded(subtype)
        syncLlmWithPreferences(subtype)
        Unit
    }

    fun syncLlmWithPreferences(subtype: Subtype) {
        val lang = langCodeFor(subtype)
        val topWords = personalModelByLanguage[lang]
            ?.snapshotStats(16)
            ?.topUnigrams
            ?.map { it.first }
            ?: emptyList()
        llmPredictor.syncWithPreferences(topWords)
    }

    suspend fun importCustomLlmModel(uri: Uri, displayName: String): Result<File> {
        return llmPredictor.importCustomModel(uri, displayName)
    }

    suspend fun runLlmBenchmark(onProgress: (String) -> Unit): Result<BenchmarkSummary> {
        return llmPredictor.runOnDeviceBenchmark(onProgress)
    }

    fun precomputeLlmContext(textBefore: String) {
        if (prefs.llm.engineMode.get() == PredictionEngineMode.NGRAM_ONLY) return
        if (!llmPredictor.isReady) return
        llmPredictor.precomputeContextAsync(textBefore)
    }

    fun scoreLlmCandidatesIfWarm(textBefore: String, candidates: Array<String>): FloatArray? {
        val mode = prefs.llm.engineMode.get()
        if (mode != PredictionEngineMode.LLM_HYBRID && mode != PredictionEngineMode.RANDOMIZED_AB) return null
        return llmPredictor.scoreCandidatesIfWarm(textBefore, candidates)
    }

    fun runShadowLlmGlideComparison(
        textBefore: String,
        topTraces: List<ScoredCandidateTrace>,
        llmWeight: Float,
    ) {
        if (prefs.llm.engineMode.get() != PredictionEngineMode.SHADOW_AB) return
        if (!llmPredictor.isReady || topTraces.size < 2) return
        val candidateWords = Array(topTraces.size) { topTraces[it].word }
        ioScope.launch {
            val result = llmPredictor.scoreCandidatesAsync(textBefore, candidateWords) ?: return@launch
            val (boosts, evalMs) = result
            if (boosts.size != topTraces.size) return@launch
            val ngramTop1 = topTraces[0].word
            var bestIdx = 0
            var bestScore = Float.NEGATIVE_INFINITY
            for (i in topTraces.indices) {
                val score = topTraces[i].totalScore + llmWeight * boosts[i]
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = i
                }
            }
            val llmTop1 = topTraces[bestIdx].word
            val shortCtx = textBefore.trimEnd().takeLast(32)
            InferenceDiagnostics.recordShadowAb(
                ShadowAbEntry(
                    timestampMs = System.currentTimeMillis(),
                    context = shortCtx,
                    ngramTop1 = ngramTop1,
                    llmTop1 = llmTop1,
                    agreed = ngramTop1.equals(llmTop1, ignoreCase = true),
                    llmEvalMs = evalMs,
                )
            )
        }
    }

    override suspend fun spell(
        subtype: Subtype,
        word: String,
        precedingWords: List<String>,
        followingWords: List<String>,
        maxSuggestionCount: Int,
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
        isPrivateSession: Boolean,
    ): List<SuggestionCandidate> {
        val startNs = System.nanoTime()
        val lang = langCodeFor(subtype)
        val locale = subtype.primaryLocale.base
        ensureLanguageLoaded(subtype)
        val engine = engineByLanguage.withLock { it[lang] } ?: return emptyList()
        val personalModel = getOrCreatePersonalModel(lang, locale)
        personalModel.useBundledModel = prefs.suggestion.bundledNgramsEnabled.get()
        val textBefore = content.surroundingText.textBefore

        val composingWord = extractActiveWord(content)
        if (composingWord.isNullOrEmpty()) {
            // Next-word predictions when cursor is right after a space following a word
            if (content.selection.isNotCollapsed()) return emptyList()
            if (textBefore.isEmpty() || !textBefore.last().isWhitespace() || textBefore.last() == '\n') {
                return emptyList()
            }
            if (!prefs.suggestion.nextWordPredictionsEnabled.get()) {
                precomputeLlmContext(textBefore)
                return emptyList()
            }
            val (prevPrevWord, prevWord) = PersonalLanguageModel.extractContextWordsBeforeActive(textBefore)
            if (prevWord == null) return emptyList()
            val suppressed = getSuppressedWordsSet()
            val maxNext = maxCandidateCount.coerceAtMost(5)
            val ngramNextWords = personalModel.predictNextWords(
                prevWord = prevWord,
                maxCount = maxNext,
                canonicalFormatter = { wordKey ->
                    if (suppressed.contains(wordKey)) {
                        null
                    } else {
                        engine.canonicalWord(wordKey)
                    }
                },
                prevPrevWord = prevPrevWord,
            )
            val engineMode = prefs.llm.engineMode.get()
            suspend fun computeLlmFusedNextWords(): List<String> {
                val llmRaw = llmPredictor.predictNextWords(textBefore, 16)
                if (llmRaw.isEmpty()) return ngramNextWords
                val fusedScores = LinkedHashMap<String, Float>()
                for ((rawWord, logProb) in llmRaw) {
                    val lowerKey = PersonalLanguageModel.normalizeApostrophe(rawWord).lowercase(locale)
                    if (suppressed.contains(lowerKey)) continue
                    val canonical = engine.canonicalWord(lowerKey)
                        ?: if (engine.containsExact(rawWord)) rawWord else continue
                    val llmBoost = (logProb + 10f).coerceIn(0f, 10f)
                    val personalBoost = personalModel.getContextBoost(prevWord, canonical, prevPrevWord)
                    val score = llmBoost * 0.65f + personalBoost * 1.15f
                    val existing = fusedScores[canonical]
                    if (existing == null || score > existing) {
                        fusedScores[canonical] = score
                    }
                }
                // Blend strong personal/bundled n-gram next-word habits so personal style stays respected
                for ((rank, w) in ngramNextWords.withIndex()) {
                    val personalBoost = personalModel.getContextBoost(prevWord, w, prevPrevWord)
                    val ngramFallbackScore = personalBoost * 1.15f + (2.2f - rank * 0.35f)
                    val existing = fusedScores[w]
                    if (existing == null || ngramFallbackScore > existing) {
                        fusedScores[w] = ngramFallbackScore
                    }
                }
                return fusedScores.entries
                    .sortedByDescending { it.value }
                    .take(maxNext)
                    .map { it.key }
            }

            val nextWords = when {
                engineMode == PredictionEngineMode.LLM_HYBRID && llmPredictor.isReady -> {
                    computeLlmFusedNextWords()
                }
                engineMode == PredictionEngineMode.RANDOMIZED_AB && llmPredictor.isReady -> {
                    val llmNext = computeLlmFusedNextWords()
                    val pickLlm = ThreadLocalRandom.current().nextBoolean()
                    val disagreed = ngramNextWords.firstOrNull() != llmNext.firstOrNull()
                    InferenceDiagnostics.recordNextWordAbShown(
                        arm = if (pickLlm) AbArm.LLM else AbArm.NGRAM,
                        modelLabel = llmPredictor.currentModelLabel,
                        disagreed = disagreed,
                    )
                    if (pickLlm) llmNext else ngramNextWords
                }
                else -> {
                    if (engineMode == PredictionEngineMode.SHADOW_AB && llmPredictor.isReady) {
                        llmPredictor.precomputeContextAsync(textBefore)
                    }
                    ngramNextWords
                }
            }
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000f
            InferenceDiagnostics.recordTapTrace(
                TapQueryTrace(
                    timestampMs = System.currentTimeMillis(),
                    input = "",
                    prevPrevWord = prevPrevWord,
                    prevWord = prevWord,
                    isNextWordMode = true,
                    inferenceTimeMs = elapsedMs,
                    topResults = nextWords,
                )
            )
            return nextWords.map { word ->
                WordSuggestionCandidate(
                    text = word,
                    confidence = 0.8,
                    isEligibleForAutoCommit = false,
                    sourceProvider = this@LatinLanguageProvider,
                )
            }
        }

        val (prevPrevWord, prevWord) = PersonalLanguageModel.extractContextWordsBeforeActive(textBefore)
        val isTitleCase = composingWord.first().isUpperCase() &&
            (composingWord.length == 1 || composingWord.drop(1).all { it.isLowerCase() })
        val isAllCaps = composingWord.length > 1 && composingWord.all { it.isUpperCase() }

        val shortcutCandidates = shortcutsByLanguage[lang]?.get(composingWord)?.map { (w, freq) ->
            WordSuggestionCandidate(w, confidence = freq / 255.0, sourceProvider = this@LatinLanguageProvider)
        } ?: emptyList()

        val engineSuggestions = engine.suggest(
            rawInput = composingWord,
            maxCount = maxCandidateCount,
            layoutId = subtype.layoutId,
            personalBoostProvider = { cand -> personalModel.getContextBoost(prevWord, cand, prevPrevWord) },
        )

        // User dictionary words are already merged into WordSuggestionEngine at load/add time,
        // so engine.containsExact() checks both bundled and user dictionaries in O(1) with no DB I/O.
        val offerAddWord = !isPrivateSession &&
            composingWord.length >= 2 &&
            composingWord.any { it.isLetter() } &&
            !engine.containsExact(composingWord)

        val candidates = ArrayList<SuggestionCandidate>(maxCandidateCount)
        val seen = HashSet<String>()
        for (sc in shortcutCandidates) {
            if (candidates.size >= maxCandidateCount) break
            val textStr = sc.text.toString()
            if (seen.add(textStr.lowercase(locale))) {
                candidates.add(sc)
            }
        }
        for (s in engineSuggestions) {
            if (candidates.size >= maxCandidateCount) break
            if (!seen.add(s.word.lowercase(locale))) continue
            val formatted = when {
                isAllCaps -> s.word.uppercase(locale)
                isTitleCase -> s.word.replaceFirstChar { if (it.isLowerCase()) it.titlecase(locale) else it.toString() }
                else -> s.word
            }
            candidates.add(
                WordSuggestionCandidate(
                    text = formatted,
                    confidence = s.freq / 255.0,
                    isEligibleForAutoCommit = false,
                    sourceProvider = this@LatinLanguageProvider,
                )
            )
        }

        if (offerAddWord) {
            val addCandidate = AddWordSuggestionCandidate(
                word = composingWord,
                sourceProvider = this@LatinLanguageProvider,
            )
            if (candidates.size >= maxCandidateCount) {
                candidates.removeAt(candidates.lastIndex)
            }
            candidates.add(0, addCandidate)
        }

        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000f
        InferenceDiagnostics.recordTapTrace(
            TapQueryTrace(
                timestampMs = System.currentTimeMillis(),
                input = composingWord,
                prevPrevWord = prevPrevWord,
                prevWord = prevWord,
                isNextWordMode = false,
                inferenceTimeMs = elapsedMs,
                topResults = candidates.take(5).map { it.text.toString() },
            )
        )
        return candidates
    }

    private fun extractActiveWord(content: K3Content): String? {
        val fromComposition = content.compositionText?.trim()
        if (!fromComposition.isNullOrEmpty()) return fromComposition
        if (content.selection.isNotCollapsed()) return null
        val textBefore = content.surroundingText.textBefore
        if (textBefore.isEmpty()) return null
        var start = textBefore.length
        while (start > 0) {
            val ch = textBefore[start - 1]
            if (ch.isLetter() || ch == '\'' || ch == '’') {
                start--
            } else {
                break
            }
        }
        return if (start < textBefore.length) textBefore.substring(start) else null
    }

    override suspend fun notifySuggestionAccepted(subtype: Subtype, candidate: SuggestionCandidate) {
        flogDebug { candidate.toString() }
        if (candidate is AddWordSuggestionCandidate) {
            addWordToUserDictionary(candidate.word)
        }
    }

    private fun getSuppressedWordsSet(): Set<String> {
        cachedSuppressedWords?.let { return it }
        val raw = prefs.dictionary.suppressedWords.get()
        val parsed = if (raw.isBlank()) {
            emptySet()
        } else {
            raw.lineSequence()
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .toHashSet()
        }
        cachedSuppressedWords = parsed
        return parsed
    }

    private suspend fun saveSuppressedWordsSet(words: Set<String>) {
        cachedSuppressedWords = words.toHashSet()
        prefs.dictionary.suppressedWords.set(words.sorted().joinToString("\n"))
    }

    private suspend fun addWordToUserDictionary(rawWord: String) = withContext(Dispatchers.IO) {
        val word = rawWord.trim()
        if (word.isEmpty()) return@withContext
        val freq = 220

        // If this word was previously suppressed, un-suppress it
        val lower = word.lowercase(Locale.ROOT)
        val suppressed = getSuppressedWordsSet()
        if (suppressed.contains(lower)) {
            saveSuppressedWordsSet(suppressed - lower)
        }

        try {
            val dictManager = DictionaryManager.default()
            dictManager.loadUserDictionariesIfNecessary()
            val dao = dictManager.florisUserDictionaryDao()
            if (dao != null && dao.queryExact(word, null).isEmpty()) {
                dao.insert(
                    UserDictionaryEntry(
                        id = 0,
                        word = word,
                        freq = freq,
                        locale = null,
                        shortcut = null,
                    )
                )
            }
        } catch (e: Exception) {
            flogError { "Failed to insert '$word' into user dictionary: $e" }
        }

        val locales = localeByLanguage.withLock { HashMap(it) }
        val updatedLangs = wordDataByLanguage.withLock { byLang ->
            byLang.map { (lang, map) ->
                val locale = locales[lang] ?: Locale.forLanguageTag(lang)
                val targetLower = word.lowercase(locale)
                var existingFreq = 0
                val iter = map.entries.iterator()
                while (iter.hasNext()) {
                    val entry = iter.next()
                    if (entry.key.lowercase(locale) == targetLower) {
                        existingFreq = maxOf(existingFreq, entry.value)
                        iter.remove()
                    }
                }
                map[word] = maxOf(existingFreq, freq)
                lang to LinkedHashMap(map)
            }
        }
        for ((lang, mapCopy) in updatedLangs) {
            val locale = locales[lang] ?: Locale.forLanguageTag(lang)
            val newList = mapCopy.keys.toList()
            val newEngine = WordSuggestionEngine(mapCopy, locale)
            wordListByLanguage.withLock { it[lang] = newList }
            engineByLanguage.withLock { it[lang] = newEngine }
            wordFreqSnapshotByLanguage[lang] = mapCopy
            engineSnapshotByLanguage[lang] = newEngine
            cachedNextLetterKey = null
            val model = getOrCreatePersonalModel(lang, locale)
            model.rememberDisplayCase(word)
            model.recordWord(word, weight = 1.5f)
            schedulePersonalModelSave(lang, model)
        }
        tryOrNull { glideTypingManager.refreshDictionary() }
    }

    override suspend fun notifySuggestionReverted(subtype: Subtype, candidate: SuggestionCandidate) {
        flogDebug { candidate.toString() }
    }

    override suspend fun removeSuggestion(subtype: Subtype, candidate: SuggestionCandidate): Boolean {
        flogDebug { candidate.toString() }
        val word = candidate.text.toString().trim()
        if (word.isEmpty()) return false
        return withContext(Dispatchers.IO) {
            val locale = subtype.primaryLocale.base
            val lower = word.lowercase(locale)
            var removedFromUserDict = false

            // 1. Delete from KBoard user dictionary if present (case-insensitive)
            try {
                val dictManager = DictionaryManager.default()
                dictManager.loadUserDictionariesIfNecessary()
                val dao = dictManager.florisUserDictionaryDao()
                if (dao != null) {
                    val allEntries = dao.queryAll()
                    for (entry in allEntries) {
                        if (entry.word.lowercase(locale) == lower) {
                            dao.delete(entry)
                            removedFromUserDict = true
                        }
                    }
                }
            } catch (e: Exception) {
                flogError { "Failed to remove '$word' from user dictionary: $e" }
            }

            // 2. Also add to persistent suppressed-words list so bundled words stay removed too
            val suppressed = getSuppressedWordsSet()
            val addedToSuppressed = !suppressed.contains(lower)
            if (addedToSuppressed) {
                saveSuppressedWordsSet(suppressed + lower)
            }

            // 2b. Remove from personal language models and persist immediately
            for (model in personalModelByLanguage.values) {
                model.removeWord(word)
                model.saveToDiskIfDirty()
            }

            // 3. Remove from all loaded in-memory language dictionaries & rebuild engines immediately
            var removedFromMemory = false
            val locales = localeByLanguage.withLock { HashMap(it) }
            val updatedLangs = wordDataByLanguage.withLock { byLang ->
                byLang.map { (lang, map) ->
                    val langLocale = locales[lang] ?: Locale.forLanguageTag(lang)
                    val keysToRemove = map.keys.filter { it.lowercase(langLocale) == lower }
                    for (k in keysToRemove) {
                        map.remove(k)
                        removedFromMemory = true
                    }
                    lang to LinkedHashMap(map)
                }
            }
            if (removedFromMemory) {
                for ((lang, mapCopy) in updatedLangs) {
                    val langLocale = locales[lang] ?: Locale.forLanguageTag(lang)
                    val newList = mapCopy.keys.toList()
                    val newEngine = WordSuggestionEngine(mapCopy, langLocale)
                    wordListByLanguage.withLock { it[lang] = newList }
                    engineByLanguage.withLock { it[lang] = newEngine }
                    wordFreqSnapshotByLanguage[lang] = mapCopy
                    engineSnapshotByLanguage[lang] = newEngine
                    cachedNextLetterKey = null
                }
                tryOrNull { glideTypingManager.refreshDictionary() }
            }

            val didRemove = removedFromUserDict || removedFromMemory || addedToSuppressed
            if (didRemove) {
                Handler(Looper.getMainLooper()).post {
                    Toast.makeText(
                        appContext,
                        "Removed \"$word\" from dictionary",
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            }
            didRemove
        }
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

    fun getFrequencySync(subtype: Subtype, word: String): Double {
        val lang = langCodeFor(subtype)
        val map = wordFreqSnapshotByLanguage[lang] ?: return 0.0
        return (map[word] ?: 0) / 255.0
    }

    override suspend fun getFrequencyForWord(subtype: Subtype, word: String): Double {
        val lang = langCodeFor(subtype)
        wordFreqSnapshotByLanguage[lang]?.let { map ->
            return (map[word] ?: 0) / 255.0
        }
        val dict = ensureLanguageLoaded(subtype)
        return dict.getOrDefault(word, 0) / 255.0
    }

    fun getContextBoostSync(
        subtype: Subtype,
        previousWord: String?,
        word: String,
        prevPrevWord: String? = null,
    ): Float {
        val lang = langCodeFor(subtype)
        val model = personalModelByLanguage[lang] ?: return 0f
        model.useBundledModel = prefs.suggestion.bundledNgramsEnabled.get()
        return model.getContextBoost(previousWord, word, prevPrevWord)
    }

    override suspend fun getContextBoostForWord(
        subtype: Subtype,
        previousWord: String?,
        word: String,
        prevPrevWord: String?,
    ): Float {
        val lang = langCodeFor(subtype)
        val model = personalModelByLanguage[lang] ?: getOrCreatePersonalModel(lang, subtype.primaryLocale.base)
        model.useBundledModel = prefs.suggestion.bundledNgramsEnabled.get()
        return model.getContextBoost(previousWord, word, prevPrevWord)
    }

    fun getDictionarySizeSync(subtype: Subtype): Int {
        val lang = langCodeFor(subtype)
        return wordFreqSnapshotByLanguage[lang]?.size ?: 0
    }

    fun getNextLetterWeightsSync(subtype: Subtype, prefix: String): FloatArray? {
        val lang = langCodeFor(subtype)
        val engine = engineSnapshotByLanguage[lang] ?: return null
        val cacheKey = "$lang|$prefix"
        if (cachedNextLetterKey == cacheKey) {
            return cachedNextLetterWeights
        }
        val weights = engine.computeNextLetterWeights(prefix)
        cachedNextLetterKey = cacheKey
        cachedNextLetterWeights = weights
        return weights
    }

    fun getSuppressedWordsList(): List<String> {
        return getSuppressedWordsSet().sorted()
    }

    suspend fun restoreSuppressedWord(word: String) = withContext(Dispatchers.IO) {
        val lower = word.trim().lowercase(Locale.ROOT)
        if (lower.isEmpty()) return@withContext
        val suppressed = getSuppressedWordsSet()
        if (!suppressed.contains(lower)) return@withContext
        saveSuppressedWordsSet(suppressed - lower)
        // Force reload of cached dictionaries so the restored bundled word reappears immediately
        wordDataByLanguage.withLock { it.clear() }
        wordListByLanguage.withLock { it.clear() }
        engineByLanguage.withLock { it.clear() }
        wordFreqSnapshotByLanguage.clear()
        engineSnapshotByLanguage.clear()
        cachedNextLetterKey = null
        tryOrNull { glideTypingManager.refreshDictionary() }
    }

    suspend fun snapshotPersonalStats(subtype: Subtype, topLimit: Int = 15): PersonalLanguageModel.StatsSnapshot {
        ensureLanguageLoaded(subtype)
        val lang = langCodeFor(subtype)
        val model = getOrCreatePersonalModel(lang, subtype.primaryLocale.base)
        return model.snapshotStats(topLimit)
    }

    suspend fun resetPersonalModel(subtype: Subtype) = withContext(Dispatchers.IO) {
        val lang = langCodeFor(subtype)
        val model = getOrCreatePersonalModel(lang, subtype.primaryLocale.base)
        model.clearAll()
        tryOrNull { glideTypingManager.onLanguageModelUpdated() }
    }

    suspend fun exportPersonalModelJson(subtype: Subtype): String = withContext(Dispatchers.IO) {
        ensureLanguageLoaded(subtype)
        val lang = langCodeFor(subtype)
        val model = getOrCreatePersonalModel(lang, subtype.primaryLocale.base)
        model.exportJson()
    }

    override suspend fun recordWordCommitted(
        subtype: Subtype,
        word: String,
        previousWord: String?,
        weight: Float,
        isPrivateSession: Boolean,
        prevPrevWord: String?,
    ) {
        if (isPrivateSession) return
        val lang = langCodeFor(subtype)
        val locale = subtype.primaryLocale.base
        val lower = PersonalLanguageModel.normalizeApostrophe(word.trim()).lowercase(locale)
        if (getSuppressedWordsSet().contains(lower)) return
        val model = getOrCreatePersonalModel(lang, locale)
        if (model.recordWord(word, previousWord, weight, prevPrevWord)) {
            schedulePersonalModelSave(lang, model)
            tryOrNull { glideTypingManager.onLanguageModelUpdated() }
        }
    }

    override suspend fun undoWordCommitted(
        subtype: Subtype,
        word: String,
        previousWord: String?,
        weight: Float,
        prevPrevWord: String?,
    ) {
        val lang = langCodeFor(subtype)
        val locale = subtype.primaryLocale.base
        val model = getOrCreatePersonalModel(lang, locale)
        model.undoWord(word, previousWord, weight, prevPrevWord)
        schedulePersonalModelSave(lang, model)
        tryOrNull { glideTypingManager.onLanguageModelUpdated() }
    }

    override suspend fun destroy() {
        for ((_, job) in saveJobsByLanguage) {
            job.cancel()
        }
        saveJobsByLanguage.clear()
        for (model in personalModelByLanguage.values) {
            model.saveToDiskIfDirty()
        }
        personalModelByLanguage.clear()
        wordDataByLanguage.withLock { it.clear() }
        wordListByLanguage.withLock { it.clear() }
        engineByLanguage.withLock { it.clear() }
        localeByLanguage.withLock { it.clear() }
        llmPredictor.shutdown()
    }
}
