/*
 * Copyright (C) 2021-2025 The FlorisBoard Contributors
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

package dev.patrickgold.florisboard.ime.nlp

import android.content.Context
import android.net.Uri
import android.os.SystemClock
import android.util.LruCache
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.clipboardManager
import dev.patrickgold.florisboard.ime.clipboard.provider.ClipboardItem
import dev.patrickgold.florisboard.ime.clipboard.provider.ItemType
import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.media.emoji.EmojiSuggestionProvider
import dev.patrickgold.florisboard.ime.nlp.latin.LatinLanguageProvider
import dev.patrickgold.florisboard.ime.nlp.latin.LlmStatus
import dev.patrickgold.florisboard.inferFlorisApplication
import dev.patrickgold.florisboard.lib.util.NetworkUtils
import dev.patrickgold.florisboard.subtypeManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.florisboard.lib.kotlin.guardedByLock
import org.florisboard.lib.kotlin.collectLatestIn
import org.k3lp.runtime.K3Content
import org.k3lp.runtime.K3TextRange
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.properties.Delegates

private const val BLANK_STR_PATTERN = "^\\s*$"

class NlpManager(context: Context) {
    private val blankStrRegex = Regex(BLANK_STR_PATTERN)

    private val prefs by FlorisPreferenceStore
    val appContext = context.inferFlorisApplication()
    val imeController = appContext.imeController
    private val clipboardManager by context.clipboardManager()
    private val subtypeManager by context.subtypeManager()

    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
    private val clipboardSuggestionProvider = ClipboardSuggestionProvider(context)
    private val emojiSuggestionProvider = EmojiSuggestionProvider(context)
    private val latinLanguageProvider = LatinLanguageProvider(context)
    private val providers = guardedByLock {
        mapOf(
            LatinLanguageProvider.ProviderId to ProviderInstanceWrapper(latinLanguageProvider),
        )
    }
    // lock unnecessary because values constant
    private val providersForceSuggestionOn = mutableMapOf<String, Boolean>()

    private val internalSuggestionsGuard = Mutex()
    private val activeSuggestJob = AtomicReference<Job?>(null)
    private var internalSuggestions by Delegates.observable(SystemClock.uptimeMillis() to listOf<SuggestionCandidate>()) { _, _, _ ->
        scope.launch { assembleCandidates() }
    }

    private val _activeCandidatesFlow = MutableStateFlow(listOf<SuggestionCandidate>())
    val activeCandidatesFlow = _activeCandidatesFlow.asStateFlow()
    inline var activeCandidates
        get() = activeCandidatesFlow.value
        private set(v) {
            _activeCandidatesFlow.value = v
        }

    val debugOverlaySuggestionsInfos = LruCache<Long, Pair<String, SpellingResult>>(10)
    var debugOverlayVersion = MutableStateFlow(0)

    init {
        PerfLogger.init(context)
        scope.launch(Dispatchers.IO) {
            InferenceDiagnostics.captureBaselineMemoryIfUnset()
        }
        clipboardManager.primaryClipFlow.collectLatestIn(scope) {
            assembleCandidates()
        }
        prefs.suggestion.enabled.asFlow().collectLatestIn(scope) {
            assembleCandidates()
        }
        prefs.glide.enabled.asFlow().collectLatestIn(scope) {
            assembleCandidates()
        }
        prefs.clipboard.suggestionEnabled.asFlow().collectLatestIn(scope) {
            assembleCandidates()
        }
        prefs.emoji.suggestionEnabled.asFlow().collectLatestIn(scope) {
            assembleCandidates()
        }
        subtypeManager.activeSubtypeFlow.collectLatestIn(scope) { subtype ->
            preload(subtype)
        }
        prefs.llm.engineMode.asFlow().collectLatestIn(scope) {
            latinLanguageProvider.syncLlmWithPreferences(subtypeManager.activeSubtype)
        }
        prefs.llm.modelChoice.asFlow().collectLatestIn(scope) {
            latinLanguageProvider.syncLlmWithPreferences(subtypeManager.activeSubtype)
        }
        prefs.llm.personalStylePriming.asFlow().collectLatestIn(scope) {
            latinLanguageProvider.syncLlmWithPreferences(subtypeManager.activeSubtype)
        }
        prefs.llm.threadCount.asFlow().collectLatestIn(scope) {
            latinLanguageProvider.syncLlmWithPreferences(subtypeManager.activeSubtype)
        }
        prefs.llm.perfLoggingEnabled.asFlow().collectLatestIn(scope) { enabled ->
            PerfLogger.enabled = enabled
        }
        prefs.llm.perfLogIncludeText.asFlow().collectLatestIn(scope) { include ->
            PerfLogger.includeText = include
        }
    }

    /**
     * Gets the punctuation rule from the currently active subtype and returns it. Falls back to a default one if the
     * subtype does not exist or defines an invalid punctuation rule.
     *
     * @return The punctuation rule or a fallback.
     */
    fun getActivePunctuationRule(): PunctuationRule {
        return getPunctuationRule(subtypeManager.activeSubtype)
    }

    /**
     * Gets the punctuation rule from the given subtype and returns it. Falls back to a default one if the subtype does
     * not exist or defines an invalid punctuation rule.
     *
     * @return The punctuation rule or a fallback.
     */
    fun getPunctuationRule(subtype: Subtype): PunctuationRule {
        return PunctuationRule.Fallback
    }

    private suspend fun getSpellingProvider(subtype: Subtype): SpellingProvider {
        return providers.withLock { it[subtype.nlpProviders.spelling] }?.provider as? SpellingProvider
            ?: FallbackNlpProvider
    }

    private suspend fun getSuggestionProvider(subtype: Subtype): SuggestionProvider {
        return providers.withLock { it[subtype.nlpProviders.suggestion] }?.provider as? SuggestionProvider
            ?: FallbackNlpProvider
    }

    fun preload(subtype: Subtype) {
        scope.launch {
            emojiSuggestionProvider.preload(subtype)
            providers.withLock { providers ->
                subtype.nlpProviders.forEach { _, providerId ->
                    providers[providerId]?.let { provider ->
                        provider.createIfNecessary()
                        provider.preload(subtype)
                    }
                }
            }
        }
    }

    /**
     * Spell wrapper helper which calls the spelling provider and returns the result. Coroutine management must be done
     * by the source spell checker service.
     */
    suspend fun spell(
        subtype: Subtype,
        word: String,
        precedingWords: List<String>,
        followingWords: List<String>,
        maxSuggestionCount: Int,
    ): SpellingResult {
        return getSpellingProvider(subtype).spell(
            subtype = subtype,
            word = word,
            precedingWords = precedingWords,
            followingWords = followingWords,
            maxSuggestionCount = maxSuggestionCount,
            isPrivateSession = false,
        )
    }

    suspend fun determineLocalComposing(
        textBeforeSelection: CharSequence, breakIterators: BreakIteratorGroup, localLastCommitPosition: Int
    ): K3TextRange {
        return getSuggestionProvider(subtypeManager.activeSubtype).determineLocalComposing(
            subtypeManager.activeSubtype, textBeforeSelection, breakIterators, localLastCommitPosition
        )
    }

    fun providerForcesSuggestionOn(subtype: Subtype): Boolean {
        // Using a cache because I have no idea how fast the runBlocking is
        return providersForceSuggestionOn.getOrPut(subtype.nlpProviders.suggestion) {
            runBlocking {
                getSuggestionProvider(subtype).forcesSuggestionOn
            }
        }
    }

    fun isSuggestionOn(): Boolean =
        prefs.suggestion.enabled.get()
            || prefs.glide.enabled.get()
            || prefs.emoji.suggestionEnabled.get()
            || providerForcesSuggestionOn(subtypeManager.activeSubtype)

    fun suggest(subtype: Subtype, content: K3Content) {
        val reqTime = SystemClock.uptimeMillis()
        val newJob = scope.launch {
            val isPrivate = imeController.snapshotState().flags.isIncognitoMode
            val maxCandidates = prefs.suggestion.maxSuggestionCount.get().coerceIn(3, 8)
            val textBefore = content.surroundingText.textBefore
            val isExplicitColonQuery = prefs.emoji.suggestionType.get().prefix.let { p ->
                p.isNotEmpty() && textBefore.substringAfterLast(' ').startsWith(p)
            }
            val emojiSuggestions = when {
                prefs.emoji.suggestionEnabled.get() -> {
                    emojiSuggestionProvider.suggest(
                        subtype = subtype,
                        content = content,
                        maxCandidateCount = if (isExplicitColonQuery) {
                            prefs.emoji.suggestionCandidateMaxCount.get()
                        } else {
                            2
                        },
                        isPrivateSession = isPrivate,
                    )
                }
                else -> emptyList()
            }
            val suggestions = when {
                emojiSuggestions.isNotEmpty() && isExplicitColonQuery -> {
                    emptyList()
                }
                else -> {
                    getSuggestionProvider(subtype).suggest(
                        subtype = subtype,
                        content = content,
                        maxCandidateCount = maxCandidates,
                        isPrivateSession = isPrivate,
                    )
                }
            }
            internalSuggestionsGuard.withLock {
                if (internalSuggestions.first < reqTime) {
                    internalSuggestions = reqTime to buildList {
                        if (isExplicitColonQuery) {
                            addAll(emojiSuggestions)
                            addAll(suggestions)
                        } else {
                            // Keep word corrections / "+ word" in primary slots, append contextual emojis cleanly
                            val wordSlots = if (emojiSuggestions.isNotEmpty()) {
                                (maxCandidates - emojiSuggestions.size).coerceAtLeast(2)
                            } else {
                                maxCandidates
                            }
                            addAll(suggestions.take(wordSlots))
                            addAll(emojiSuggestions)
                        }
                    }
                }
            }
        }
        activeSuggestJob.getAndSet(newJob)?.cancel()
    }

    fun suggestDirectly(suggestions: List<SuggestionCandidate>) {
        val reqTime = SystemClock.uptimeMillis()
        runBlocking {
            internalSuggestions = reqTime to suggestions
        }
    }

    fun clearSuggestions() {
        val reqTime = SystemClock.uptimeMillis()
        runBlocking {
            internalSuggestions = reqTime to emptyList()
        }
    }

    fun getAutoCommitCandidate(): SuggestionCandidate? {
        return activeCandidates.firstOrNull { it.isEligibleForAutoCommit }
    }

    fun removeSuggestion(subtype: Subtype, candidate: SuggestionCandidate): Boolean {
        return runBlocking {
            val provider = candidate.sourceProvider
                ?: if (candidate is WordSuggestionCandidate) getSuggestionProvider(subtype) else null
            provider?.removeSuggestion(subtype, candidate) == true
        }.also { result ->
            if (result) {
                scope.launch {
                    // Immediately strip the removed candidate from current suggestions
                    internalSuggestionsGuard.withLock {
                        val filtered = internalSuggestions.second.filterNot {
                            it.text.toString().equals(candidate.text.toString(), ignoreCase = true)
                        }
                        internalSuggestions = SystemClock.uptimeMillis() to filtered
                    }
                    // Need to re-trigger the suggestions algorithm
                    if (candidate is ClipboardSuggestionCandidate) {
                        assembleCandidates()
                    } else {
                        suggest(subtypeManager.activeSubtype, imeController.snapshotState().content)
                    }
                }
            }
        }
    }

    fun getListOfWords(subtype: Subtype): List<String> {
        return runBlocking { getSuggestionProvider(subtype).getListOfWords(subtype) }
    }

    fun getFrequencyForWord(subtype: Subtype, word: String): Double {
        if (subtype.nlpProviders.suggestion == LatinLanguageProvider.ProviderId) {
            return latinLanguageProvider.getFrequencySync(subtype, word)
        }
        return runBlocking { getSuggestionProvider(subtype).getFrequencyForWord(subtype, word) }
    }

    fun getContextBoostForWord(
        subtype: Subtype,
        previousWord: String?,
        word: String,
        prevPrevWord: String? = null,
    ): Float {
        if (subtype.nlpProviders.suggestion == LatinLanguageProvider.ProviderId) {
            return latinLanguageProvider.getContextBoostSync(subtype, previousWord, word, prevPrevWord)
        }
        return runBlocking {
            getSuggestionProvider(subtype).getContextBoostForWord(subtype, previousWord, word, prevPrevWord)
        }
    }

    fun recordWordCommitted(
        subtype: Subtype,
        word: String,
        previousWord: String?,
        weight: Float = 1.0f,
        isPrivateSession: Boolean = false,
        prevPrevWord: String? = null,
    ) {
        if (isPrivateSession) return
        scope.launch {
            getSuggestionProvider(subtype).recordWordCommitted(
                subtype = subtype,
                word = word,
                previousWord = previousWord,
                weight = weight,
                isPrivateSession = false,
                prevPrevWord = prevPrevWord,
            )
        }
    }

    fun undoWordCommitted(
        subtype: Subtype,
        word: String,
        previousWord: String?,
        weight: Float = 1.0f,
        prevPrevWord: String? = null,
    ) {
        scope.launch {
            getSuggestionProvider(subtype).undoWordCommitted(
                subtype = subtype,
                word = word,
                previousWord = previousWord,
                weight = weight,
                prevPrevWord = prevPrevWord,
            )
        }
    }

    suspend fun snapshotPersonalStats(
        subtype: Subtype,
        topLimit: Int = 15,
    ): dev.patrickgold.florisboard.ime.nlp.latin.PersonalLanguageModel.StatsSnapshot {
        return latinLanguageProvider.snapshotPersonalStats(subtype, topLimit)
    }

    fun getDictionarySize(subtype: Subtype): Int = latinLanguageProvider.getDictionarySizeSync(subtype)

    fun getNextLetterWeightsSync(subtype: Subtype, prefix: String): FloatArray? =
        latinLanguageProvider.getNextLetterWeightsSync(subtype, prefix)

    fun getContextualEmojiSuggestions(word: String, maxCount: Int = 2): List<SuggestionCandidate> {
        if (!prefs.emoji.suggestionEnabled.get() || !prefs.emoji.contextualSuggestions.get()) {
            return emptyList()
        }
        return emojiSuggestionProvider.suggestContextualForWord(word, maxCount)
    }

    fun notifyEmojiSuggestionAccepted(subtype: Subtype, candidate: EmojiSuggestionCandidate) {
        scope.launch {
            emojiSuggestionProvider.notifySuggestionAccepted(subtype, candidate)
        }
    }

    fun getSuppressedWords(): List<String> = latinLanguageProvider.getSuppressedWordsList()

    suspend fun restoreSuppressedWord(word: String) = latinLanguageProvider.restoreSuppressedWord(word)

    suspend fun resetPersonalModel(subtype: Subtype) = latinLanguageProvider.resetPersonalModel(subtype)

    suspend fun exportPersonalModelJson(subtype: Subtype): String = latinLanguageProvider.exportPersonalModelJson(subtype)

    val llmStatusFlow: StateFlow<LlmStatus>
        get() = latinLanguageProvider.llmStatusFlow

    val activeLlmModelLabel: String
        get() = latinLanguageProvider.activeLlmModelLabel

    fun syncLlmWithPreferences() {
        latinLanguageProvider.syncLlmWithPreferences(subtypeManager.activeSubtype)
    }

    suspend fun importCustomLlmModel(uri: Uri, displayName: String): Result<File> {
        return latinLanguageProvider.importCustomLlmModel(uri, displayName)
    }

    suspend fun runLlmBenchmark(onProgress: (String) -> Unit): Result<BenchmarkSummary> {
        return latinLanguageProvider.runLlmBenchmark(onProgress)
    }

    fun precomputeLlmContext(textBefore: String) {
        latinLanguageProvider.precomputeLlmContext(textBefore)
    }

    fun scoreLlmCandidatesIfWarm(textBefore: String, candidates: Array<String>): FloatArray? {
        return latinLanguageProvider.scoreLlmCandidatesIfWarm(textBefore, candidates)
    }

    fun runShadowLlmGlideComparison(
        textBefore: String,
        topTraces: List<ScoredCandidateTrace>,
        llmWeight: Float,
    ) {
        latinLanguageProvider.runShadowLlmGlideComparison(textBefore, topTraces, llmWeight)
    }

    private fun assembleCandidates() {
        runBlocking {
            val candidates = when {
                isSuggestionOn() -> {
                    clipboardSuggestionProvider.suggest(
                        subtype = Subtype.DEFAULT,
                        content = imeController.snapshotState().content,
                        maxCandidateCount = prefs.suggestion.maxSuggestionCount.get().coerceIn(3, 8),
                        isPrivateSession = false,
                    ).ifEmpty {
                        buildList {
                            internalSuggestionsGuard.withLock {
                                addAll(internalSuggestions.second)
                            }
                        }
                    }
                }
                else -> emptyList()
            }
            activeCandidates = candidates
            autoExpandCollapseSmartbarActions(candidates, NlpInlineAutofill.suggestions.value)
        }
    }

    fun autoExpandCollapseSmartbarActions(list1: List<*>?, list2: List<*>?) {
        if (!prefs.smartbar.enabled.get()) {// || !prefs.smartbar.sharedActionsAutoExpandCollapse.get()) {
            return
        }
        // TODO: this is a mess and needs to be cleaned up in v0.5 with the NLP development
        /*if (keyboardManager.inputEventDispatcher.isRepeatableCodeLastDown()
            && !keyboardManager.inputEventDispatcher.isPressed(KeyCode.DELETE)
            && !keyboardManager.inputEventDispatcher.isPressed(KeyCode.FORWARD_DELETE)
            || keyboardManager.activeState.isActionsOverflowVisible
        ) {
            return // We do not auto switch if a repeatable action key was last pressed or if the actions overflow
                   // menu is visible to prevent annoying UI changes
        }*/
        val isSelection = imeController.snapshotState().content.selection.isNotCollapsed()
        val isExpanded = list1.isNullOrEmpty() && list2.isNullOrEmpty() || isSelection
        scope.launch {
            prefs.smartbar.sharedActionsExpandWithAnimation.set(false)
            prefs.smartbar.sharedActionsExpanded.set(isExpanded)
        }
    }

    fun addToDebugOverlay(word: String, info: SpellingResult) {
        debugOverlaySuggestionsInfos.put(System.currentTimeMillis(), word to info)
        debugOverlayVersion.update { it + 1 }
    }

    fun clearDebugOverlay() {
        debugOverlaySuggestionsInfos.evictAll()
        debugOverlayVersion.update { it + 1 }
    }

    private class ProviderInstanceWrapper(val provider: NlpProvider) {
        private var isInstanceAlive = AtomicBoolean(false)

        suspend fun createIfNecessary() {
            if (!isInstanceAlive.getAndSet(true)) provider.create()
        }

        suspend fun preload(subtype: Subtype) {
            provider.preload(subtype)
        }

        suspend fun destroyIfNecessary() {
            if (isInstanceAlive.getAndSet(true)) provider.destroy()
        }
    }

    inner class ClipboardSuggestionProvider internal constructor(private val context: Context) : SuggestionProvider {
        private var lastClipboardItemId: Long = -1

        override val providerId = "org.florisboard.nlp.providers.clipboard"

        override suspend fun create() {
            // Do nothing
        }

        override suspend fun preload(subtype: Subtype) {
            // Do nothing
        }

        override suspend fun suggest(
            subtype: Subtype,
            content: K3Content,
            maxCandidateCount: Int,
            isPrivateSession: Boolean,
        ): List<SuggestionCandidate> {
            // Check if enabled
            if (!prefs.clipboard.suggestionEnabled.get()) return emptyList()

            val text = buildString {
                // TODO hack
                append(content.surroundingText.textBefore)
                append(content.surroundingText.textSelected)
                append(content.surroundingText.textAfter)
            }
            val currentItem = validateClipboardItem(clipboardManager.primaryClip, lastClipboardItemId, text)
                ?: return emptyList()

            return buildList {
                val now = System.currentTimeMillis()
                if ((now - currentItem.creationTimestampMs) < prefs.clipboard.suggestionTimeout.get() * 1000) {
                    add(
                        ClipboardSuggestionCandidate(
                            currentItem,
                            sourceProvider = this@ClipboardSuggestionProvider,
                            context = context,
                            showSensitive = prefs.clipboard.historyShowSensitiveEnabled.get(),
                        )
                    )
                    if (currentItem.isSensitive) {
                        return@buildList
                    }
                    if (currentItem.type == ItemType.TEXT) {
                        val text = currentItem.stringRepresentation()
                        val matches = buildList {
                            addAll(NetworkUtils.getEmailAddresses(text))
                            addAll(NetworkUtils.getUrls(text))
                            addAll(NetworkUtils.getPhoneNumbers(text))
                        }
                        matches.forEachIndexed { i, match ->
                            val isUniqueMatch = matches.subList(0, i).all { prevMatch ->
                                prevMatch.value != match.value && prevMatch.range.intersect(match.range).isEmpty()
                            }
                            if (match.value != text && isUniqueMatch) {
                                add(ClipboardSuggestionCandidate(
                                    clipboardItem = currentItem.copy(
                                        // TODO: adjust regex of phone number so we don't need to manually strip the
                                        //  parentheses from the match results
                                        text = if (match.value.startsWith("(") && match.value.endsWith(")")) {
                                            match.value.substring(1, match.value.length - 1)
                                        } else {
                                            match.value
                                        }
                                    ),
                                    sourceProvider = this@ClipboardSuggestionProvider,
                                    context = context,
                                ))
                            }
                        }
                    }
                }
            }
        }

        override suspend fun notifySuggestionAccepted(subtype: Subtype, candidate: SuggestionCandidate) {
            if (candidate is ClipboardSuggestionCandidate) {
                lastClipboardItemId = candidate.clipboardItem.id
            }
        }

        override suspend fun notifySuggestionReverted(subtype: Subtype, candidate: SuggestionCandidate) {
            // Do nothing
        }

        override suspend fun removeSuggestion(subtype: Subtype, candidate: SuggestionCandidate): Boolean {
            if (candidate is ClipboardSuggestionCandidate) {
                lastClipboardItemId = candidate.clipboardItem.id
                return true
            }
            return false
        }

        override suspend fun getListOfWords(subtype: Subtype): List<String> {
            return emptyList()
        }

        override suspend fun getFrequencyForWord(subtype: Subtype, word: String): Double {
            return 0.0
        }

        override suspend fun destroy() {
            // Do nothing
        }

        private fun validateClipboardItem(currentItem: ClipboardItem?, lastItemId: Long, contentText: String) =
            currentItem?.takeIf {
                // Check if already used
                it.id != lastItemId
                    // Check if content is empty
                    && contentText.isBlank()
                    // Check if clipboard content has any valid characters
                    && !currentItem.text.isNullOrBlank()
                    && !blankStrRegex.matches(currentItem.text)
            }
    }
}
