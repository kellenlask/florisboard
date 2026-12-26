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

package dev.patrickgold.florisboard.app.settings.gestures

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Analytics
import androidx.compose.material3.ListItemDefaults
import androidx.compose.runtime.Composable
import dev.patrickgold.florisboard.R
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.app.LocalNavController
import dev.patrickgold.florisboard.app.Routes
import dev.patrickgold.florisboard.app.components.FlorisScreenNg
import dev.patrickgold.florisboard.app.components.ScrollableScreenColumn
import dev.patrickgold.florisboard.app.components.SegmentedListColumn
import dev.patrickgold.florisboard.ime.text.gestures.SwipeAction
import dev.patrickgold.jetpref.datastore.ui.DialogSliderPreference
import dev.patrickgold.jetpref.datastore.ui.ExperimentalJetPrefDatastoreUi
import dev.patrickgold.jetpref.datastore.ui.ListPreference
import dev.patrickgold.jetpref.datastore.ui.Preference
import dev.patrickgold.jetpref.datastore.ui.SwitchPreference
import dev.patrickgold.jetpref.datastore.ui.listPrefEntries
import org.florisboard.lib.compose.stringRes

@OptIn(ExperimentalJetPrefDatastoreUi::class)
@Composable
fun GesturesScreen() {
    val prefs by FlorisPreferenceStore
    val navController = LocalNavController.current

    FlorisScreenNg(
        title = stringRes(R.string.settings__gestures__title),
        previewFieldVisible = true,
    ) { contentPadding ->
        ScrollableScreenColumn(contentPadding) {
            SegmentedListColumn(title = stringRes(R.string.pref__glide__title)) {
                val count = 7
                SwitchPreference(
                    prefs.glide.enabled,
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    title = stringRes(R.string.pref__glide__enabled__label),
                    summary = stringRes(R.string.pref__glide__enabled__summary),
                )
                DialogSliderPreference(
                    prefs.glide.triggerKeyWidthPercent,
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    title = "Glide trigger distance",
                    valueLabel = { "${"%.2f".format(it / 100f)}× key width" },
                    min = 40,
                    max = 120,
                    stepIncrement = 4,
                    enabledIf = { prefs.glide.enabled isEqualTo true },
                )
                SwitchPreference(
                    prefs.glide.showTrail,
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    title = stringRes(R.string.pref__glide__show_trail__label),
                    summary = stringRes(R.string.pref__glide__show_trail__summary),
                    enabledIf = { prefs.glide.enabled isEqualTo true },
                )
                DialogSliderPreference(
                    prefs.glide.trailDuration,
                    shapes = ListItemDefaults.segmentedShapes(3, count),
                    title = stringRes(R.string.pref__glide_trail_fade_duration),
                    valueLabel = { stringRes(R.string.unit__milliseconds__symbol, "v" to it) },
                    min = 0,
                    max = 500,
                    stepIncrement = 10,
                    enabledIf = { prefs.glide.enabled isEqualTo true && prefs.glide.showTrail isEqualTo true },
                )
                SwitchPreference(
                    prefs.glide.showPreview,
                    shapes = ListItemDefaults.segmentedShapes(4, count),
                    title = stringRes(R.string.pref__glide__show_preview),
                    enabledIf = { prefs.glide.enabled isEqualTo true },
                )
                DialogSliderPreference(
                    prefs.glide.previewRefreshDelay,
                    shapes = ListItemDefaults.segmentedShapes(5, count),
                    title = stringRes(R.string.pref__glide_preview_refresh_delay),
                    valueLabel = { stringRes(R.string.unit__milliseconds__symbol, "v" to it) },
                    min = 50,
                    max = 500,
                    stepIncrement = 25,
                    enabledIf = { prefs.glide.enabled isEqualTo true && prefs.glide.showPreview isEqualTo true },
                )
                SwitchPreference(
                    prefs.glide.immediateBackspaceDeletesWord,
                    shapes = ListItemDefaults.segmentedShapes(6, count),
                    title = stringRes(R.string.pref__glide__immediate_backspace_deletes_word__label),
                    summary = "Deletes the last glide-typed word while keeping its preceding space",
                    enabledIf = { prefs.glide.enabled isEqualTo true },
                )
            }

            SegmentedListColumn(title = "Spacebar Cursor Scrubbing") {
                val count = 4
                ListPreference(
                    prefs.gestures.spaceBarSwipeLeft,
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    title = stringRes(R.string.pref__gestures__space_bar_swipe_left__label),
                    entries = listPrefEntries {
                        entry(key = SwipeAction.MOVE_CURSOR_LEFT, label = "Move cursor left")
                        entry(key = SwipeAction.NO_ACTION, label = "Disabled")
                    },
                )
                ListPreference(
                    prefs.gestures.spaceBarSwipeRight,
                    shapes = ListItemDefaults.segmentedShapes(1, count),
                    title = stringRes(R.string.pref__gestures__space_bar_swipe_right__label),
                    entries = listPrefEntries {
                        entry(key = SwipeAction.MOVE_CURSOR_RIGHT, label = "Move cursor right")
                        entry(key = SwipeAction.NO_ACTION, label = "Disabled")
                    },
                )
                DialogSliderPreference(
                    prefs.gestures.spaceBarScrubStepDp,
                    shapes = ListItemDefaults.segmentedShapes(2, count),
                    title = "Cursor scrub step distance",
                    valueLabel = { "$it dp / char" },
                    min = 6,
                    max = 24,
                    stepIncrement = 1,
                )
                DialogSliderPreference(
                    prefs.gestures.spaceBarScrubDeadzoneDp,
                    shapes = ListItemDefaults.segmentedShapes(3, count),
                    title = "Cursor scrub activation deadzone",
                    valueLabel = { "$it dp" },
                    min = 8,
                    max = 32,
                    stepIncrement = 2,
                )
            }

            SegmentedListColumn(title = "Advanced Tuning") {
                val count = 1
                Preference(
                    shapes = ListItemDefaults.segmentedShapes(0, count),
                    icon = Icons.Default.Analytics,
                    title = "Inference Lab & Live Stats",
                    summary = "Tune classifier weights (frequency prior, n-grams, turns, acronyms) and view live swipe diagnostics",
                    onClick = { navController.navigate(Routes.Settings.InferenceLab) },
                )
            }
        }
    }
}
