/*
 * Copyright (C) 2021-2026 The FlorisBoard Contributors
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

package dev.patrickgold.florisboard.app.settings.typing

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.LibraryBooks
import androidx.compose.material.icons.filled.Analytics
import androidx.compose.material3.ListItemDefaults
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.vectorResource
import dev.patrickgold.florisboard.R
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.app.LocalNavController
import dev.patrickgold.florisboard.app.Routes
import dev.patrickgold.florisboard.app.components.FlorisScreenNg
import dev.patrickgold.florisboard.app.components.ScrollableScreenColumn
import dev.patrickgold.florisboard.app.components.SegmentedListColumn
import dev.patrickgold.florisboard.app.enumDisplayEntriesOf
import dev.patrickgold.florisboard.ime.keyboard.IncognitoMode
import dev.patrickgold.florisboard.ime.keyboard3.touch.ShiftKeyBehavior
import dev.patrickgold.jetpref.datastore.ui.DialogSliderPreference
import dev.patrickgold.jetpref.datastore.ui.ExperimentalJetPrefDatastoreUi
import dev.patrickgold.jetpref.datastore.ui.ListPreference
import dev.patrickgold.jetpref.datastore.ui.Preference
import dev.patrickgold.jetpref.datastore.ui.SwitchPreference
import org.florisboard.lib.android.AndroidVersion
import org.florisboard.lib.compose.stringRes

@OptIn(ExperimentalJetPrefDatastoreUi::class)
@Composable
fun TypingScreen() {
    val prefs by FlorisPreferenceStore
    val navController = LocalNavController.current

    FlorisScreenNg(
        title = stringRes(R.string.settings__typing__title),
        previewFieldVisible = true,
    ) { contentPadding ->
        ScrollableScreenColumn(contentPadding) {
            SegmentedListColumn(title = stringRes(R.string.pref__typing_caps_group__title)) {
                val count = 6
                SwitchPreference(
                    prefs.typing.autoCapitalization,
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    title = stringRes(R.string.pref__correction__auto_capitalization__label),
                    summary = stringRes(R.string.pref__correction__auto_capitalization__summary),
                )
                SwitchPreference(
                    prefs.typing.autoCapitalizeStandaloneI,
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    title = "Auto-capitalize standalone 'i'",
                    summary = "Capitalize standalone English 'i' on space, punctuation, apostrophe, or next glide word",
                )
                SwitchPreference(
                    prefs.typing.autoCapitalizeStandaloneIInUri,
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    title = "Auto-capitalize 'i' in browser search bars",
                    summary = "Capitalize standalone 'i' in search queries while leaving URLs untouched",
                    enabledIf = { prefs.typing.autoCapitalizeStandaloneI isEqualTo true },
                )
                SwitchPreference(
                    prefs.typing.adaptiveHitboxesEnabled,
                    shapes = ListItemDefaults.segmentedShapes(3, count),
                    title = "Adaptive invisible key hitboxes",
                    summary = "Subtly bias border taps toward dictionary-probable next letters without moving keys visually",
                )
                SwitchPreference(
                    prefs.typing.rememberCapsLockState,
                    shapes = ListItemDefaults.segmentedShapes(4, count),
                    title = stringRes(R.string.pref__correction__remember_caps_lock_state__label),
                    summary = stringRes(R.string.pref__correction__remember_caps_lock_state__summary),
                )
                ListPreference(
                    prefs.typing.shiftKeyBehavior,
                    shapes = ListItemDefaults.segmentedShapes(5, count),
                    title = stringRes(R.string.pref__typing__shift_key_behavior__label),
                    entries = enumDisplayEntriesOf(ShiftKeyBehavior::class),
                )
            }

            SegmentedListColumn(title = "Suggestions & Language Model") {
                val countOffset = if (AndroidVersion.ATLEAST_API30_R) 1 else 0
                val count = 7 + countOffset
                SwitchPreference(
                    prefs.suggestion.enabled,
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    title = stringRes(R.string.pref__suggestion__enabled__label),
                    summary = "Show typo corrections, completions, and next-word predictions in the Smartbar (never auto-commits)",
                )
                SwitchPreference(
                    prefs.suggestion.nextWordPredictionsEnabled,
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    title = "Next-word predictions",
                    summary = "Suggest likely next words after space using personal and bundled n-grams",
                    enabledIf = { prefs.suggestion.enabled isEqualTo true },
                )
                SwitchPreference(
                    prefs.emoji.contextualSuggestions,
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    title = "Live contextual emoji suggestions",
                    summary = "Surface matching emojis in the Smartbar when typing or gliding keywords like fire, pizza, or thanks",
                    enabledIf = { prefs.suggestion.enabled isEqualTo true },
                )
                DialogSliderPreference(
                    prefs.suggestion.maxSuggestionCount,
                    shapes = ListItemDefaults.segmentedShapes(3, count),
                    title = "Max Smartbar suggestions",
                    valueLabel = { "$it words" },
                    min = 3,
                    max = 8,
                    stepIncrement = 1,
                    enabledIf = { prefs.suggestion.enabled isEqualTo true },
                )
                SwitchPreference(
                    prefs.suggestion.personalLearningEnabled,
                    shapes = ListItemDefaults.segmentedShapes(4, count),
                    title = "Personal language model",
                    summary = "Learn your frequent words, bigrams, and trigrams locally on-device",
                )
                SwitchPreference(
                    prefs.suggestion.bundledNgramsEnabled,
                    shapes = ListItemDefaults.segmentedShapes(5, count),
                    title = "Bundled English n-grams",
                    summary = "Use built-in conversational bigrams & trigrams to disambiguate swipes and predict next words",
                )
                if (AndroidVersion.ATLEAST_API30_R) {
                    SwitchPreference(
                        prefs.suggestion.api30InlineSuggestionsEnabled,
                        shapes = ListItemDefaults.segmentedShapes(6, count),
                        title = stringRes(R.string.pref__suggestion__api30_inline_suggestions_enabled__label),
                        summary = stringRes(R.string.pref__suggestion__api30_inline_suggestions_enabled__summary),
                    )
                }
                ListPreference(
                    prefs.suggestion.incognitoMode,
                    shapes = ListItemDefaults.segmentedShapes(6 + countOffset, count),
                    icon = ImageVector.vectorResource(id = R.drawable.ic_incognito),
                    title = stringRes(R.string.pref__suggestion__incognito_mode__label),
                    entries = enumDisplayEntriesOf(IncognitoMode::class),
                )
            }

            SegmentedListColumn(title = "Dictionary & Diagnostics") {
                val count = 2
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    icon = Icons.AutoMirrored.Filled.LibraryBooks,
                    title = stringRes(R.string.settings__dictionary__title),
                    summary = "Manage user dictionary entries and restore suppressed words",
                    onClick = { navController.navigate(Routes.Settings.Dictionary) },
                )
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    icon = Icons.Default.Analytics,
                    title = "Inference Lab & Live Stats",
                    summary = "On-device LLM A/B switcher, live glide score breakdown, session latency, and weights",
                    onClick = { navController.navigate(Routes.Settings.InferenceLab) },
                )
            }
        }
    }
}
