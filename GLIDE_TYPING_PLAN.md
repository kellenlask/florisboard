# Re-enabling and Improving Glide Typing on `keyboard3`

## Goal Description
FlorisBoard's upstream migration to the new `keyboard3` (`k3lp`) layout and input engine left the Glide Typing subsystem commented out (`StatisticalGlideTypingClassifier.kt`, `GlideTypingManager.kt`, `GlideTypingGesture.kt`, `GesturesScreen.kt`, and `ImeController.emitCompletion`). Additionally, the bundled word-frequency dictionary ([data.json](file:///home/klask/Projects/florisboard/app/src/main/assets/ime/dict/data.json)) only contains English words, and the legacy classifier had several bugs and performance bottlenecks around accented characters, French ligatures (`œ`, `æ`), Spanish `ñ`, duplicate candidate scoring, and trail rendering.

This plan re-enables Glide Typing end-to-end on `keyboard3` and improves accuracy, latency, trail rendering, and multilingual support for **English (`en`)**, **Spanish (`es`)**, and **French (`fr`)**.

---

## User Review Required

> [!IMPORTANT]
> **Key Design Decisions for Review**
> 1. **Default Glide Typing State**: Since glide typing is the primary reason for this fork, we propose changing `prefs.glide.enabled` default from `false` to `true` (and `prefs.suggestion.enabled` default to `true` so the Smartbar candidate preview/alternatives row is active out of the box).
> 2. **Spanish & French Word-Frequency Dictionaries**: Currently only English (`ime/dict/data.json`, ~50k words) is bundled. We propose bundling matching 50k-word Spanish (`ime/dict/es.json`) and French (`ime/dict/fr.json`) frequency dictionaries (with `ime/dict/en.json` / `data.json` for English) and updating [LatinLanguageProvider.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/nlp/latin/LatinLanguageProvider.kt) to load the dictionary matching `subtype.primaryLocale.language` plus any words from the user's personal/system dictionary ([DictionaryManager.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/dictionary/DictionaryManager.kt)).
> 3. **Diacritic & Ligature Mapping**:
>    - On **Spanish** ([spanish.xml](file:///home/klask/Projects/florisboard/app/src/main/assets/extensions/org.florisboard.k3.foundation/keyboard/spanish.xml)), `ñ` has its own dedicated key on the home row, while acute vowels (`á, é, í, ó, ú`) and `ü` are on popups. The classifier will map `ñ` directly to the `ñ` key (and also allow `n` as a fallback) while mapping `á, é, í, ó, ú, ü` to their base vowel keys `a, e, i, o, u`.
>    - On **French** ([azerty.xml](file:///home/klask/Projects/florisboard/app/src/main/assets/extensions/org.florisboard.k3.foundation/keyboard/azerty.xml)), accented letters (`à, â, ç, é, è, ê, ë, î, ï, ô, ù, û, ü, ÿ`) will map to their base keys, and ligatures (`œ`, `æ`)—which Unicode NFD does *not* decompose—will expand to `oe` and `ae` so gliding `c-o-e-u-r` or `o-e-u-v-r-e` matches `cœur` and `œuvre`.

---

## Architecture Overview

```mermaid
flowchart LR
    PT["PointerTracker\n(handleDown / handleMove / handleUp)"] -->|TrackedPointer.Glide| KB["ImeKeyboardBox\n(Smooth fading trail in drawWithContent)"]
    PT -->|Normalized & aspect-scaled points| GTM["GlideTypingManager"]
    TK["TouchKeyboard\n(Base TouchLayer)"] -->|setLayout(keys, size, subtype)| GTM
    GTM -->|classify gesture| SGC["StatisticalGlideTypingClassifier"]
    LLP["LatinLanguageProvider\n(en / es / fr dicts + UserDict)"] -->|words & frequencies| SGC
    GTM -->|live preview & alternatives| NLP["NlpManager\n(Smartbar CandidatesRow)"]
    GTM -->|top candidate| IC["ImeController\n(commitGesture / fixCase / auto-space)"]
    NLP -->|tap alternative| IC
```

---

## Proposed Changes

### 1. Multilingual Dictionaries & `LatinLanguageProvider`

#### [NEW] `app/src/main/assets/ime/dict/es.json` & `app/src/main/assets/ime/dict/fr.json`
- Generate ~50,000-word Spanish (`es.json`) and French (`fr.json`) frequency dictionaries from open-source frequency corpora, using the same `[128..255]` log-scaled frequency mapping as `data.json` (which serves as `en`).

#### [MODIFY] [LatinLanguageProvider.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/nlp/latin/LatinLanguageProvider.kt)
- Store word-frequency maps per language code (`"en"`, `"es"`, `"fr"`) in memory on `preload(subtype)` rather than a single global English map:
  - `"es"` -> loads `"ime/dict/es.json"`
  - `"fr"` -> loads `"ime/dict/fr.json"`
  - `"en"` (and fallback) -> loads `"ime/dict/data.json"`
- Merge user dictionary entries from `DictionaryManager.default()` for the active `subtype.primaryLocale` into `getListOfWords(subtype)` and `getFrequencyForWord(subtype, word)` so custom user words are recognized by glide typing.
- Implement prefix/typing suggestions in `suggest(subtype, content, ...)` using the loaded per-language frequency dictionary when the user types normally, so the Smartbar also works for regular typing in EN/ES/FR.

---

### 2. Glide Typing Classifier Adaptation & Improvements

#### [MODIFY] [GlideTypingClassifier.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/text/gestures/GlideTypingClassifier.kt)
- Define a lightweight, engine-agnostic key geometry representation `GlideKey(val code: Int, val centerX: Float, val centerY: Float, val width: Float, val height: Float)` (constructed from `keyboard3`'s `TouchKey` bounds scaled by the keyboard's physical/pixel aspect ratio) and uncomment `fun setLayout(keys: List<GlideKey>, subtype: Subtype)`.

#### [MODIFY] [StatisticalGlideTypingClassifier.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/text/gestures/StatisticalGlideTypingClassifier.kt)
- Uncomment and port from legacy `TextKey` to `GlideKey`.
- **Fix Bug 1 (Character & Diacritic Normalization in `Pruner.getFirstKeyLastKey` and `Gesture.generateIdealGestures`)**:
  - Add a shared helper `resolveKeyCodesForChar(c: Char, keysByCharacter: SparseArrayCompat<GlideKey>): IntArray`:
    - Lowercases `c`.
    - If `keysByCharacter.containsKey(lc.code)` (e.g. `a`–`z`, or `ñ` on `spanish.xml`), uses `lc.code` directly.
    - Handles ligatures `œ` -> `['o', 'e']` and `æ` -> `['a', 'e']`.
    - Otherwise applies Unicode `Normalizer.Form.NFD` to strip diacritics (`á` -> `a`, `é` -> `e`, `ç` -> `c`, etc.) and looks up the base key in `keysByCharacter`.
    - Ignores internal apostrophes/hyphens (`'`, `’`, `-`) if they are not the key being glided, so contractions like `don't`, `it's`, `c'est`, `j'ai`, `aujourd'hui` match when gliding across their letters.
- **Fix Bug 2 (Duplicate candidate evaluation & uncached ideal gestures in `Pruner.pruneByLength`)**:
  - Previously, `pruneByLength` iterated over `idealGestures` and called `remainingWords.add(word)` inside the inner loop (adding words with double letters twice) and recomputed `Gesture.generateIdealGestures` on every frame.
  - Break out of the inner loop once a word matches the length threshold, and cache ideal gesture lengths per `(word, hasLoops)`.
- **Improve Extremity Pruning Recall**:
  - Increase `findNClosestKeys` in `pruneByExtremities` from `2` to `3` closest keys for start/end extremities so fast swipes that start or end near a key border aren't prematurely pruned.

#### [MODIFY] [GlideTypingManager.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/text/gestures/GlideTypingManager.kt)
- Uncomment `StatisticalGlideTypingClassifier(context)` and wire it to `ImeController` (`appContext.imeController`) and `NlpManager`.
- Add `setLayout(touchLayer: TouchLayer, keyboardWidthPx: Float, keyboardHeightPx: Float, subtype: Subtype)`:
  - Extracts character `TouchKey`s from `touchLayer` (keys where `!attrs.gap && attrs.layerId == null` and `attrs.output` is a single-character `K3String` whose char is a letter).
  - Converts each `TouchKey.bounds` (normalized `[0, 1]`) into pixel-scaled `GlideKey`s using `(keyboardWidthPx, keyboardHeightPx)`.
- In `updateSuggestionsAsync(maxSuggestionsToShow, commit, callback)`:
  - Formats candidates using `imeController.fixCase(word)`.
  - On `commit == true`:
    - Commits `suggestions.first()` via `imeController.updateState { commitGesture(firstWord) }`.
    - Sends the remaining candidates (`suggestions.drop(1)`) to `nlpManager.suggestDirectly(...)` as `WordSuggestionCandidate`s so the user can tap an alternative in the Smartbar to replace the glided word.
  - On `commit == false` (live preview while gliding):
    - Sends the top preview candidate(s) to `nlpManager.suggestDirectly(...)`.

---

### 3. `keyboard3` Pointer Tracking & Visual Glide Trail

#### [MODIFY] [PointerTracker.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/keyboard3/interaction/PointerTracker.kt)
- Add `TrackedPointer.Glide`:
  ```kotlin
  data class GlidePoint(
      val position: Offset,
      val timestampMs: Long,
  )

  data class Glide(
      override val id: PointerId,
      override val down: PointerInputChange,
      override val downKey: TouchKey,
      val points: List<GlidePoint>,
  ) : TrackedPointer
  ```
- Expose `trackedGlidePointer: StateFlow<TrackedPointer.Glide?>` and `fadingGlidePoints: StateFlow<List<GlidePoint>>`.
- In `handleMove(move: PointerInputChange, size: IntSize)`:
  - When `trackedGlidePointer` matches `move.id`:
    - Collect all `move.historical` points plus `move.position`, append to `trackedGlidePointer.points` (pruning points older than `trailDuration` for drawing efficiency), and forward each point to `glideTypingManager.onGlideAddPoint(...)`.
  - When `trackedOutputPointer` matches `move.id`, `glideEnabled` is true, `!longPress.shouldShowExtendedPopup()`, and `downKey` is a glidable letter key on a text layer (`Base`, `Shift`, `Caps`):
    - Check if distance from `down.position` exceeds the glide detection threshold (e.g. `0.85f * downKeyWidthPx`) and velocity/time check passes.
    - If so, cancel `longPress.extendedJob`, `repeatJob`, and `trackedMultiTapSeq`, clear `trackedOutputPointer`, initialize `trackedGlidePointer`, and replay the initial points from `down` to `move` into `glideTypingManager.onGlideAddPoint(...)`.
- In `handleUp(up: PointerInputChange, size: IntSize)`:
  - When `trackedGlidePointer` matches `up.id`:
    - Forward final point and call `glideTypingManager.onGlideComplete(...)`.
    - Move `points` into `fadingGlidePoints` so the trail smoothly fades out over `prefs.glide.trailDuration`, and clear `trackedGlidePointer`.
- In `cancelAll()` / `cancelGlide()`:
  - Call `glideTypingManager.onGlideCancelled()` and clear `trackedGlidePointer`.

#### [MODIFY] [ImeKeyboardBox.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/keyboard3/ui/ImeKeyboardBox.kt)
- Observe `subtypeManager.activeSubtypeFlow` and `activeTouchKeyboard.layers[ImeLayerIds.Base]` + keyboard pixel size, calling `glideTypingManager.setLayout(...)` whenever the base layout, subtype, or dimensions change.
- Query the theme for `FlorisImeUi.GlideTrail.elementName`:
  ```kotlin
  val glideTrailStyle = rememberSnyggThemeQuery(FlorisImeUi.GlideTrail.elementName)
  val glideTrailColor = glideTrailStyle.foreground(default = Color(0xFF4CAF50))
  ```
- In `.drawWithContent`:
  - Render a smooth, tapered, time-fading glide trail from `trackedGlidePointer?.points` (or `fadingGlidePoints` during fade-out) using quadratic Bezier / interpolated segments with radius and alpha tapering based on point age (`now - point.timestampMs` relative to `trailDuration`).

---

### 4. Word Commit, Auto-Spacing, Candidate Replacement & Backspace-Deletes-Word in `ImeController`

#### [MODIFY] [ImeController.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/ime/keyboard3/ImeController.kt)
- Track gesture commit state (`lastGestureCommitLength: Int = 0`):
  - Reset `lastGestureCommitLength = 0` on normal character `emitText`, `emitEnter`, or external cursor/selection changes.
- Add `fixCase(word: String): String`:
  - Uses `state.flags.inputShiftState` and `subtypeManager.activeSubtype.primaryLocale.base`:
    - `CAPS_LOCK` -> `word.uppercase(locale)`
    - `SHIFTED_MANUAL`, `SHIFTED_AUTOMATIC` -> `word.replaceFirstChar { if (it.isLowerCase()) it.titlecase(locale) else it.toString() }`
    - `UNSHIFTED` -> `word`
- Add `UpdateImeStateScope.commitGesture(word: String): Boolean`:
  - Guard against empty `word` or `state.editor.info.isRawInputEditor`.
  - Apply `val casedWord = fixCase(word)`.
  - Determine if a leading auto-space ("phantom space") should be inserted before `casedWord`:
    - Inspect `state.content.surroundingText.textBefore.lastOrNull()`: if it is a letter, digit, or closing/sentence punctuation (`.,!?;:)'"»`) and the selection is collapsed, prepend `" "`.
  - Emit the resulting string via `super.emitText(textToEmit.asK3String())`, push to `expectedContentQueue`, set `lastGestureCommitLength = textToEmit.length`, and call `reevaluateInputShiftState()`.
- Implement `UpdateImeStateScope.emitCompletion(candidate: SuggestionCandidate): Boolean`:
  - When the user taps a candidate in the Smartbar:
    - If `lastGestureCommitLength > 0` (the user just glided a word and tapped an alternative candidate in the Smartbar):
      - Delete the last `lastGestureCommitLength` chars (or replace that range) and insert the selected candidate (with the leading space preserved if one was part of the gesture commit), updating `lastGestureCommitLength` and clearing Smartbar candidates.
    - Else if `state.content.composition != null && state.content.composition!!.isNotCollapsed()`:
      - Replace the active composition range with `candidate.text` + trailing space (or auto-space), and clear Smartbar candidates.
    - Else:
      - Commit `candidate.text` (with leading space if preceded by a word character).
- Update `UpdateImeStateScope.emitBackspace()`:
  - If `lastGestureCommitLength > 0 && prefs.glide.immediateBackspaceDeletesWord.get()`:
    - Delete the entire `lastGestureCommitLength` characters before the cursor in one step (removing the just-glided word and its auto-inserted leading space), reset `lastGestureCommitLength = 0`, clear Smartbar suggestions, and `reevaluateInputShiftState()`.
  - Otherwise perform normal `super.emitBackspace()`.

---

### 5. Settings UI & Default Preferences

#### [MODIFY] [AppPrefs.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/app/AppPrefs.kt)
- Set `glide.enabled` default to `true`.
- Ensure `suggestion.enabled` default is `true` so Smartbar glide previews and alternative word suggestions display by default.

#### [MODIFY] [GesturesScreen.kt](file:///home/klask/Projects/florisboard/app/src/main/kotlin/dev/patrickgold/florisboard/app/settings/gestures/GesturesScreen.kt)
- Remove the `"Glide typing is currently not available..."` info banner.
- Uncomment the `PreferenceGroup(title = stringRes(R.string.pref__glide__title))` block (Enable glide typing, Show glide trail, Trail fade duration, Show glide typing preview, Preview refresh delay, Immediate backspace deletes word).

---

## Verification Plan

### Automated & Unit Verification
1. **Dictionary Validation Script**:
   - Verify that `data.json` (EN), `es.json` (ES), and `fr.json` (FR) are valid JSON maps of `String -> Int` (`1..255`), contain common accented words (`español`, `mañana`, `niño`, `corazón`, `français`, `cœur`, `œuvre`, `être`, `déjà`), and load cleanly.
2. **Classifier & Pruner Verification**:
   - Write a unit test in `app/src/test/kotlin/dev/patrickgold/florisboard/ime/text/gestures/StatisticalGlideTypingClassifierTest.kt` verifying:
     - Synthetic ideal gestures on `qwerty` (EN), `spanish` (ES), and `azerty` (FR) layouts classify to the expected target words.
     - Spanish words with `ñ` (`mañana`, `niño`) and acute accents (`corazón`, `también`) classify accurately on the 10-10-7 Spanish layout.
     - French words with diacritics (`français`, `déjà`, `être`) and ligatures (`cœur`, `œuvre`) classify accurately on the 10-10-7 AZERTY layout.
     - Words with double letters (`hello`, `pool`, `poll`) classify properly without duplicate entries in the candidate list.

### Manual Verification
1. Open FlorisBoard in any text field and glide across keys on the **English (QWERTY)**, **Spanish (QWERTY with `ñ`)**, and **French (AZERTY)** subtypes:
   - Verify the smooth fading glide trail renders while swiping and fades out over `trailDuration`.
   - Verify live word preview appears in the Smartbar while gliding.
   - Verify lifting the finger commits the top word with automatic leading space between words and proper capitalization when Shift or Caps Lock is active.
   - Verify tapping an alternative suggestion in the Smartbar replaces the just-glided word.
   - Verify pressing Backspace immediately after gliding deletes the entire glided word (and its auto-inserted space).
   - Verify normal single taps, long-press popups, key repeat on Backspace, and Shift/Symbol layer peeking continue to work without interference.
