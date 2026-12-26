package dev.patrickgold.florisboard.ime.text.gestures

import dev.patrickgold.florisboard.ime.core.Subtype
import dev.patrickgold.florisboard.ime.nlp.AbArm
import dev.patrickgold.florisboard.ime.nlp.AbSwipeDecision
import dev.patrickgold.florisboard.ime.nlp.GlideSwipeTrace
import dev.patrickgold.florisboard.ime.nlp.InferenceDiagnostics
import dev.patrickgold.florisboard.ime.nlp.PerfLogger
import dev.patrickgold.florisboard.ime.nlp.ScoredCandidateTrace
import dev.patrickgold.florisboard.ime.nlp.ShadowAbEntry
import dev.patrickgold.florisboard.ime.nlp.ShadowAbOutcome
import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.floats.shouldBeGreaterThan
import io.kotest.matchers.shouldBe

class LlmHybridGlideTest : FunSpec({
    fun buildQwertyKeys(): List<GlideKey> {
        val rows = listOf("qwertyuiop", "asdfghjkl", "zxcvbnm")
        val rowOffsets = listOf(0f, 0.5f, 1.5f)
        val keyW = 100f
        val keyH = 120f
        return buildList {
            for ((rIdx, row) in rows.withIndex()) {
                for ((cIdx, ch) in row.withIndex()) {
                    add(
                        GlideKey(
                            code = ch.code,
                            centerX = (cIdx + rowOffsets[rIdx] + 0.5f) * keyW,
                            centerY = (rIdx + 0.5f) * keyH,
                            width = keyW,
                            height = keyH,
                        )
                    )
                }
            }
        }
    }

    fun feedWordPath(classifier: StatisticalGlideTypingClassifier, keys: List<GlideKey>, word: String) {
        val byCode = keys.associateBy { it.code }
        val pts = word.mapNotNull { byCode[it.code] }
        for (i in pts.indices) {
            val a = pts[i]
            classifier.addGesturePoint(a.centerX, a.centerY, force = i == 0 || i == pts.lastIndex)
            if (i + 1 < pts.size) {
                val b = pts[i + 1]
                for (step in 1..4) {
                    val t = step / 5f
                    classifier.addGesturePoint(
                        a.centerX + (b.centerX - a.centerX) * t,
                        a.centerY + (b.centerY - a.centerY) * t,
                        force = false,
                    )
                }
            }
        }
    }

    test("LLM hybrid scorer re-ranks geometrically close candidates and populates llmBoostTerm") {
        val keys = buildQwertyKeys()
        val vocab = listOf("well", "we'll", "wall", "will")
        val freqs = mapOf("well" to 235.0 / 255.0, "we'll" to 215.0 / 255.0, "wall" to 190.0 / 255.0, "will" to 225.0 / 255.0)
        var capturedTrace: GlideSwipeTrace? = null
        var llmWeight = 0.0f

        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { vocab },
            frequencyProvider = { _, w -> freqs[w] ?: 0.5 },
            weightsProvider = { StatisticalGlideTypingClassifier.ScoringWeights(llmWeight = llmWeight) },
            traceListener = { capturedTrace = it },
            llmTopCandidateScorer = { ctx, candidates ->
                FloatArray(candidates.size) { i ->
                    when {
                        ctx.contains("I think") && candidates[i] == "we'll" -> 9.0f
                        ctx.contains("I think") && candidates[i] == "well" -> 1.0f
                        else -> 0f
                    }
                }
            },
        )
        classifier.setLayout(keys, Subtype.DEFAULT)

        // Baseline (llmWeight = 0): "well" and "we'll" share an identical QWERTY path, so higher-freq "well" wins
        feedWordPath(classifier, keys, "well")
        val baseline = classifier.getSuggestions(
            maxSuggestionCount = 4,
            gestureCompleted = true,
            previousWord = "think",
            contextText = "I think ",
        )
        baseline.first() shouldBe "well"
        capturedTrace!!.topCandidates.first().llmBoostTerm shouldBe 0f

        // LLM Hybrid (llmWeight = 0.50): context "I think " flips top-1 to "we'll"
        llmWeight = 0.50f
        val hybrid = classifier.getSuggestions(
            maxSuggestionCount = 4,
            gestureCompleted = true,
            previousWord = "think",
            contextText = "I think ",
        )
        hybrid.first() shouldBe "we'll"
        val traceAfter = requireNotNull(capturedTrace)
        traceAfter.topCandidates.first().word shouldBe "we'll"
        traceAfter.topCandidates.first().llmBoostTerm shouldBeGreaterThan 4.0f
    }

    test("Shadow A/B callback runs on commit with top candidate traces, not on preview") {
        val keys = buildQwertyKeys()
        val vocab = listOf("from", "form", "firm")
        var shadowCalls = 0
        var lastShadowTraces: List<ScoredCandidateTrace> = emptyList()

        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { vocab },
            frequencyProvider = { _, _ -> 200.0 / 255.0 },
            shadowComparisonCallback = { _, traces, _ ->
                shadowCalls++
                lastShadowTraces = traces
            },
        )
        classifier.setLayout(keys, Subtype.DEFAULT)
        feedWordPath(classifier, keys, "from")

        classifier.getSuggestions(3, gestureCompleted = false, previousWord = "the", contextText = "fill out the ")
        shadowCalls shouldBe 0

        classifier.getSuggestions(3, gestureCompleted = true, previousWord = "the", contextText = "fill out the ")
        shadowCalls shouldBe 1
        lastShadowTraces.size shouldBe 3
    }

    test("InferenceDiagnostics tracks LLM eval latencies and Shadow A/B agreement stats") {
        InferenceDiagnostics.resetSessionStats()
        InferenceDiagnostics.recordLlmEvalLatency(12.0f)
        InferenceDiagnostics.recordLlmEvalLatency(24.0f)
        InferenceDiagnostics.recordShadowAb(
            ShadowAbEntry(1L, "fill out the", ngramTop1 = "from", llmTop1 = "form", agreed = false, llmEvalMs = 15.0f)
        )
        InferenceDiagnostics.recordShadowAb(
            ShadowAbEntry(2L, "on my", ngramTop1 = "way", llmTop1 = "way", agreed = true, llmEvalMs = 11.0f)
        )
        InferenceDiagnostics.recordShadowAb(
            ShadowAbEntry(3L, "see you", ngramTop1 = "soon", llmTop1 = "soon", agreed = true, llmEvalMs = 10.0f)
        )

        val snap = InferenceDiagnostics.statsFlow.value
        snap.shadowTotal shouldBe 3
        snap.shadowAgreed shouldBe 2
        snap.shadowAgreementPct!! shouldBeGreaterThan 66.0f
        snap.recentShadowDisagreements.size shouldBe 1
        snap.recentShadowDisagreements.first().llmTop1 shouldBe "form"
        snap.avgLlmEvalMs shouldBe 18.0f

        InferenceDiagnostics.resetSessionStats()
    }

    test("InferenceDiagnostics resolves Shadow A/B disagreement outcomes and KV/warm-hit metrics") {
        InferenceDiagnostics.resetSessionStats()

        // 1. Disagreement -> user replaces via Smartbar with LLM's word -> LLM_WIN
        InferenceDiagnostics.recordGlideCommit("from")
        InferenceDiagnostics.recordShadowAb(
            ShadowAbEntry(10L, "fill out the", ngramTop1 = "from", llmTop1 = "form", agreed = false, llmEvalMs = 14f)
        )
        InferenceDiagnostics.recordSmartbarGlideReplacement("from", "form")

        // 2. Disagreement -> user moves on to next word without undoing -> NGRAM_KEPT
        InferenceDiagnostics.recordGlideCommit("well")
        InferenceDiagnostics.recordShadowAb(
            ShadowAbEntry(20L, "did really", ngramTop1 = "well", llmTop1 = "we'll", agreed = false, llmEvalMs = 12f)
        )
        InferenceDiagnostics.recordGlideCommit("today")

        // 3. Disagreement -> user backspaces and manually types a 3rd word -> BOTH_WRONG
        InferenceDiagnostics.recordGlideCommit("food")
        InferenceDiagnostics.recordShadowAb(
            ShadowAbEntry(30L, "looks really", ngramTop1 = "food", llmTop1 = "good", agreed = false, llmEvalMs = 11f)
        )
        InferenceDiagnostics.recordGlideBackspaceUndo("food")
        InferenceDiagnostics.recordManualWordCommitted("cool")

        // Warm-hit and KV reuse metrics
        InferenceDiagnostics.recordLlmWarmLookup(hit = true, scoreWordsUs = 45f)
        InferenceDiagnostics.recordLlmWarmLookup(hit = true, scoreWordsUs = 55f)
        InferenceDiagnostics.recordLlmWarmLookup(hit = false)
        InferenceDiagnostics.recordLlmEvalLatency(ms = 60f, totalTokens = 20, reusedTokens = 0, evaluatedTokens = 20, cpuDeltaMs = 180f)
        InferenceDiagnostics.recordLlmEvalLatency(ms = 12f, totalTokens = 22, reusedTokens = 20, evaluatedTokens = 2, cpuDeltaMs = 30f)

        val snap = InferenceDiagnostics.statsFlow.value
        snap.shadowLlmWins shouldBe 1
        snap.shadowNgramKept shouldBe 1
        snap.shadowBothWrong shouldBe 1
        snap.recentShadowDisagreements.first { it.timestampMs == 10L }.outcome shouldBe ShadowAbOutcome.LLM_WIN
        snap.recentShadowDisagreements.first { it.timestampMs == 20L }.outcome shouldBe ShadowAbOutcome.NGRAM_KEPT
        snap.recentShadowDisagreements.first { it.timestampMs == 30L }.outcome shouldBe ShadowAbOutcome.BOTH_WRONG
        snap.llmWarmHitRatePct!! shouldBeGreaterThan 66.0f
        snap.kvCacheReusePct!! shouldBeGreaterThan 47.0f
        snap.avgScoreWordsUs shouldBe 50f
        PerfLogger.formatSummaryReport(snap).contains("LLM wins=1") shouldBe true

        InferenceDiagnostics.resetSessionStats()
    }

    test("Blind Randomized A/B flips arms per swipe and aggregates per-model scorecards") {
        InferenceDiagnostics.resetSessionStats()
        val keys = buildQwertyKeys()
        val vocab = listOf("well", "we'll", "wall", "will")
        val freqs = mapOf("well" to 235.0 / 255.0, "we'll" to 215.0 / 255.0, "wall" to 190.0 / 255.0, "will" to 225.0 / 255.0)
        var nextFlip = false
        var activeModel = "SmolLM2-135M"
        var returnCold = false
        val decisions = mutableListOf<AbSwipeDecision>()

        val classifier = StatisticalGlideTypingClassifier(
            wordProvider = { vocab },
            frequencyProvider = { _, w -> freqs[w] ?: 0.5 },
            weightsProvider = {
                StatisticalGlideTypingClassifier.ScoringWeights(llmWeight = 0.50f, randomizedAbMode = true)
            },
            llmTopCandidateScorer = { _, candidates ->
                if (returnCold) null else FloatArray(candidates.size) { i ->
                    when (candidates[i]) {
                        "we'll" -> 9.0f
                        "well" -> 1.0f
                        else -> 0f
                    }
                }
            },
            abCoinFlip = { nextFlip },
            abDecisionListener = { d ->
                decisions.add(d)
                InferenceDiagnostics.recordAbSwipeProposed(d)
            },
            activeModelLabelProvider = { activeModel },
        )
        classifier.setLayout(keys, Subtype.DEFAULT)
        feedWordPath(classifier, keys, "well")

        // Trial 1: coin=false (Arm A = NGRAM) -> returns "well", disagreed=true -> user backspaces it!
        nextFlip = false
        val armAResult = classifier.getSuggestions(4, gestureCompleted = true, previousWord = "think", contextText = "I think ")
        armAResult.first() shouldBe "well"
        InferenceDiagnostics.recordGlideCommit("well")
        InferenceDiagnostics.recordGlideBackspaceUndo("well")

        // Trial 2: coin=true (Arm B = LLM) -> returns "we'll", disagreed=true -> user keeps it!
        nextFlip = true
        val armBResult = classifier.getSuggestions(4, gestureCompleted = true, previousWord = "think", contextText = "I think ")
        armBResult.first() shouldBe "we'll"
        InferenceDiagnostics.recordGlideCommit("we'll")

        // Trial 3: cold fallback -> counted separately, does not pollute Arm A or Arm B
        returnCold = true
        val coldResult = classifier.getSuggestions(4, gestureCompleted = true, previousWord = "think", contextText = "I think ")
        coldResult.first() shouldBe "well"
        InferenceDiagnostics.recordGlideCommit("well")

        // Next-word A/B accept tracking
        InferenceDiagnostics.recordNextWordAbShown(AbArm.LLM, activeModel, disagreed = true)
        InferenceDiagnostics.recordNextWordAccepted()
        InferenceDiagnostics.recordNextWordAbShown(AbArm.NGRAM, activeModel, disagreed = true)

        val snap = InferenceDiagnostics.statsFlow.value
        decisions.map { it.arm } shouldBe listOf(AbArm.NGRAM, AbArm.LLM, AbArm.COLD_FALLBACK)
        val card = snap.abScorecards.single { it.modelLabel == "SmolLM2-135M" }
        card.ngramArm.commits shouldBe 1
        card.ngramArm.backspaces shouldBe 1
        card.ngramArm.disagreedRetentionPct shouldBe 0f
        card.llmArm.commits shouldBe 1
        card.llmArm.backspaces shouldBe 0
        card.llmArm.disagreedRetentionPct shouldBe 100f
        card.disagreedLiftPct shouldBe 100f
        card.coldFallbacks shouldBe 1
        card.llmArm.nextWordAcceptPct shouldBe 100f
        card.ngramArm.nextWordAcceptPct shouldBe 0f

        InferenceDiagnostics.resetSessionStats()
    }
})
