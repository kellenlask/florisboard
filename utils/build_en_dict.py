#!/usr/bin/env python3
"""
Build a curated, properly-cased English keyboard dictionary (`data.json`) from
AOSP's `en_US_wordlist.combined.gz` (Apache 2.0).

Design goals:
1. Proper nouns are stored ONLY in canonical capitalized form (`Mississippi`,
   `Monday`, `January`, `America`, `English`, `Google`, `iPhone`, `I`, `I'll`),
   so both glide typing and Smartbar suggestions emit proper capitalization even
   in lowercase mode.
2. Ambiguous common/proper words (`may`, `apple`, `bill`, `states`, `turkey`,
   `who`, `led`, ...) stay lowercase unless the capitalized form strongly
   dominates in AOSP.
3. Abbreviations and all-caps acronyms (`ABS`, `NFL`, `BBC`, `PDF`, `API`,
   `NASA`, `USA`, ...) are retained with proper uppercase casing for tap-typing
   and learn-on-use, but heavily demoted in base frequency so they don't hijack
   common glide words (`and`, `for`, `the`, ...) until the user uses them.
4. Modern everyday words that were rare or absent in AOSP's 2014 snapshot
   (`app`, `apps`, `emoji`, `lol`, `omg`, `tbh`, `yep`, `nope`, `wifi`, `API`,
   `JSON`, `GitHub`, `Spotify`, `Netflix`, ...) are supplemented/boosted cleanly.

Usage:
  python3 utils/build_en_dict.py <path/to/en_US_wordlist.combined.gz> \
      [-o app/src/main/assets/ime/dict/data.json]
"""

import argparse
import collections
import gzip
import json
import re
from pathlib import Path

# Single-character words allowed in English
ALLOWED_SINGLE_CHARS = {"a", "I"}

# Everyday abbreviations that should NOT be heavily demoted as obscure acronyms
COMMON_ABBREVIATIONS = {
    "etc", "mr", "mrs", "ms", "dr", "aka", "vs", "ok", "phd",
}

# Unambiguous proper nouns whose capitalized form should win even when AOSP
# frequency difference against lowercase is modest
FORCE_PROPER_CASE = {
    "thanksgiving": "Thanksgiving",
    "christmas": "Christmas",
    "halloween": "Halloween",
    "easter": "Easter",
    "march": "March",
    "ms": "Ms",
}

# Contraction suffixes always worth keeping regardless of possessive pruning
CONTRACTION_SUFFIXES = ("n't", "'re", "'ve", "'ll", "'d", "'m")
COMMON_S_CONTRACTIONS = {
    "it's", "that's", "what's", "let's", "he's", "she's", "there's", "here's",
    "who's", "where's", "how's", "when's", "why's", "one's", "everyone's",
    "someone's", "nobody's", "nothing's", "everything's", "something's",
    "today's", "tomorrow's", "yesterday's", "year's", "world's", "life's",
    "god's", "mom's", "dad's", "friend's", "people's", "men's", "women's",
    "children's", "child's", "kid's", "kids'", "man's", "woman's", "boy's",
    "girl's", "dog's", "cat's", "car's", "house's", "family's", "company's",
    "school's", "country's", "city's", "state's", "team's", "nation's",
}

# Modern everyday words that were absent or underrated in AOSP's 2014 corpus.
# Values are in AOSP frequency units (roughly 1..222); acronyms still undergo
# acronym demotion so they stay out of the way until learned.
MODERN_SUPPLEMENTS = {
    # Everyday words & modern tech
    "app": (145, False),
    "apps": (135, False),
    "emoji": (125, False),
    "emojis": (110, False),
    "selfie": (105, False),
    "selfies": (95, False),
    "podcast": (120, False),
    "podcasts": (110, False),
    "playlist": (110, False),
    "playlists": (98, False),
    "screenshot": (115, False),
    "screenshots": (105, False),
    "smartphone": (120, False),
    "smartphones": (108, False),
    "smartwatch": (98, False),
    "earbuds": (102, False),
    "charger": (115, False),
    "hotspot": (105, False),
    "voicemail": (110, False),
    "hashtag": (105, False),
    "meme": (115, False),
    "memes": (110, False),
    "vibe": (115, False),
    "vibes": (112, False),
    "legit": (115, False),
    "awesome": (138, False),
    "bro": (118, False),
    "dude": (122, False),
    "yep": (125, False),
    "nope": (125, False),
    "nah": (120, False),
    "yeah": (150, False),
    "okay": (152, False),
    "kinda": (130, False),
    "gonna": (140, False),
    "wanna": (138, False),
    "gotta": (130, False),
    "y'all": (118, False),
    "grey": (128, False),
    "workflow": (110, False),
    "onboarding": (95, False),
    "unsubscribe": (100, False),
    "livestream": (98, False),
    "cybersecurity": (100, False),
    "biometric": (95, False),
    "contactless": (95, False),
    "cryptocurrency": (95, False),
    "bitcoin": (105, False),
    "crypto": (105, False),
    "unfollow": (98, False),
    "airdrop": (95, False),
    "zephyr": (75, False),
    "I'm": (180, False),
    "hi": (125, False),
    # Modern brands & proper nouns
    "WiFi": (128, False),
    "Bluetooth": (118, False),
    "Android": (130, False),
    "iPhone": (132, False),
    "iPad": (115, False),
    "iOS": (112, False),
    "macOS": (98, False),
    "AirPods": (100, False),
    "YouTube": (135, False),
    "Google": (135, False),
    "Netflix": (122, False),
    "Spotify": (118, False),
    "GitHub": (108, False),
    "Uber": (118, False),
    "TikTok": (112, False),
    "Instagram": (120, False),
    "WhatsApp": (112, False),
    "Discord": (105, False),
    "Reddit": (112, False),
    "Tesla": (115, False),
    "Venmo": (105, False),
    "LinkedIn": (108, False),
    "Zoom": (118, False),
    "Slack": (110, False),
    "ChatGPT": (102, False),
    # Recognizable acronyms/slang (demoted for glide, available for tap + learn-on-use)
    "LOL": (125, True),
    "OMG": (115, True),
    "TBH": (105, True),
    "FYI": (105, True),
    "DIY": (105, True),
    "API": (115, True),
    "SDK": (100, True),
    "JSON": (105, True),
    "URL": (115, True),
    "VPN": (110, True),
    "PDF": (120, True),
    "USB": (115, True),
    "GPS": (115, True),
    "CPU": (110, True),
    "GPU": (110, True),
    "SSD": (100, True),
    "HDMI": (100, True),
    "HTML": (105, True),
    "CSS": (105, True),
    "SQL": (105, True),
    "SSH": (100, True),
    "ABS": (90, True),
    "COVID": (115, True),
    "ASAP": (115, True),
    "BTW": (110, True),
    "IMO": (100, True),
    "LMAO": (105, True),
    "IRL": (100, True),
    "FAQ": (105, True),
    "DM": (100, True),
    "AI": (120, True),
}

VALID_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]*[A-Za-z]?$")


def is_all_caps_acronym(word: str) -> bool:
    letters = [c for c in word if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def is_demoted_abbreviation(word: str, flags: set[str]) -> bool:
    lower = word.lower()
    if lower in COMMON_ABBREVIATIONS:
        return False
    if "abbreviation" in flags:
        return True
    if is_all_caps_acronym(word):
        return True
    return False


def should_keep_word_shape(word: str, freq: int) -> bool:
    if len(word) == 1:
        return word in ALLOWED_SINGLE_CHARS
    if not VALID_WORD_RE.match(word):
        return False
    # Drop obscure possessives ('s / s') to make room for real vocabulary
    lower = word.lower()
    if lower.endswith("'s"):
        if lower in COMMON_S_CONTRACTIONS:
            return True
        # Keep only very common possessives
        return freq >= 120
    if lower.endswith("'") or lower.startswith("'"):
        return False
    if "-" in word:
        # Keep only common hyphenated words
        return freq >= 95
    return True


def parse_aosp(gz_path: Path):
    by_lower = collections.defaultdict(list)
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("word="):
                continue
            parts = dict(p.split("=", 1) for p in line.split(",") if "=" in p)
            if parts.get("not_a_word") == "true":
                continue
            word = parts.get("word", "")
            freq = int(parts.get("f", "0"))
            if freq <= 0 or not word:
                continue
            flags = set(parts.get("flags", "").split(":")) - {""}
            if not should_keep_word_shape(word, freq):
                continue
            by_lower[word.lower()].append((word, freq, flags))
    return by_lower


def choose_canonical_entry(lower: str, variants: list[tuple[str, int, set[str]]]):
    """Pick a single canonical casing + combined metadata for a lowercase group."""
    if lower in FORCE_PROPER_CASE:
        target = FORCE_PROPER_CASE[lower]
        best_f = max(f for _, f, _ in variants)
        all_flags = set().union(*(fl for _, _, fl in variants))
        return target, best_f, all_flags

    if len(variants) == 1:
        return variants[0]

    variants_sorted = sorted(variants, key=lambda x: -x[1])
    lower_variant = next((v for v in variants if v[0] == lower), None)

    if lower_variant is None:
        # No lowercase form exists (e.g. TitleCase vs UPPERCASE); prefer non-all-caps
        non_caps = [v for v in variants_sorted if not is_all_caps_acronym(v[0])]
        chosen = non_caps[0] if non_caps else variants_sorted[0]
        return chosen

    top_w, top_f, top_fl = variants_sorted[0]
    low_w, low_f, low_fl = lower_variant

    if top_w == lower:
        # Lowercase is already the most frequent form (e.g. who vs WHO, will vs Will)
        return lower_variant

    # Never let an all-caps acronym override an established lowercase word
    # (e.g. LED vs led, WHO vs who, PA vs pa, ID vs id, SF vs sf)
    if is_all_caps_acronym(top_w):
        return lower_variant

    # Capitalized form beats lowercase: only force capitalized when it strongly
    # dominates (avoids capitalizing ambiguous common nouns like apple/states/turkey/lord)
    if top_f - low_f >= 28:
        return top_w, top_f, top_fl
    return lower_variant


def map_frequency(aosp_freq: int, min_aosp: int, max_aosp: int, demoted_abbr: bool) -> int:
    if demoted_abbr:
        # Compress acronyms/abbreviations to the low floor [129..144] so they
        # remain available for tap-typing and learn-on-use without hijacking
        # common glide-typed words.
        t = max(0.0, min(1.0, (aosp_freq - 40) / 140.0))
        return int(round(129 + t * 15))

    t = max(0.0, min(1.0, (aosp_freq - min_aosp) / float(max_aosp - min_aosp)))
    return int(round(128 + t * 127))


def build_dictionary(
    gz_path: Path,
    max_words: int = 50000,
    freq_reference_path: Path | None = None,
) -> dict[str, int]:
    by_lower = parse_aosp(gz_path)

    ref_freqs: dict[str, int] = {}
    if freq_reference_path is not None and freq_reference_path.exists():
        with freq_reference_path.open("r", encoding="utf-8") as f:
            raw_ref = json.load(f)
        for rw, rf in raw_ref.items():
            rl = rw.lower()
            if rl not in ref_freqs or rf > ref_freqs[rl]:
                ref_freqs[rl] = int(rf)

    resolved: dict[str, tuple[str, int, bool]] = {}
    for lower, variants in by_lower.items():
        word, freq, flags = choose_canonical_entry(lower, variants)
        demoted = is_demoted_abbreviation(word, flags)
        resolved[lower] = (word, freq, demoted)

    # Apply modern supplements / boosts
    for word, (supp_freq, is_acronym) in MODERN_SUPPLEMENTS.items():
        lower = word.lower()
        existing = resolved.get(lower)
        if existing is None:
            resolved[lower] = (word, supp_freq, is_acronym)
        else:
            ex_w, ex_f, ex_dem = existing
            # Don't let an acronym supplement overwrite a common lowercase word
            # (e.g., if a lowercase word already exists with high frequency)
            if is_acronym and not ex_dem and ex_f >= 90:
                continue
            # Prefer modern casing & higher frequency
            new_w = word if (is_acronym or any(c.isupper() for c in word)) else ex_w
            resolved[lower] = (new_w, max(ex_f, supp_freq), is_acronym)

    # Slight moderation for "OK" so it never hijacks "on"/"of"/"or" in glide,
    # while still being easy to swipe/tap.
    if "ok" in resolved:
        w, f, _ = resolved["ok"]
        resolved["ok"] = (w, min(f, 130), False)

    # Separate normal words from demoted abbreviations so acronyms don't crowd
    # out real vocabulary, while still keeping top ~900 recognizable acronyms.
    normal_entries = [(w, f) for w, f, dem in resolved.values() if not dem]
    abbr_entries = [(w, f) for w, f, dem in resolved.values() if dem]

    normal_entries.sort(key=lambda x: (-x[1], x[0]))
    abbr_entries.sort(key=lambda x: (-x[1], x[0]))

    max_abbrs = 900
    kept_abbrs = abbr_entries[:max_abbrs]
    kept_normals = normal_entries[: max_words - len(kept_abbrs)]

    min_aosp = min(f for _, f in kept_normals)
    max_aosp = max(f for _, f in kept_normals)

    final_items = []
    for w, f in kept_normals:
        aosp_mapped = map_frequency(f, min_aosp, max_aosp, demoted_abbr=False)
        ref_f = ref_freqs.get(w.lower())
        if ref_f is not None and w.lower() != "ok":
            # Blend AOSP's book/Wikipedia frequencies with modern conversational
            # wordfreq frequencies so everyday texting words (you, your, our,
            # will, good, want, have, ...) aren't under-weighted.
            final_f = int(round(0.40 * aosp_mapped + 0.60 * ref_f))
        else:
            final_f = aosp_mapped
        final_items.append((w, max(128, min(255, final_f))))
    for w, f in kept_abbrs:
        final_items.append((w, map_frequency(f, min_aosp, max_aosp, demoted_abbr=True)))

    # Sort descending by final frequency, then alphabetically
    final_items.sort(key=lambda x: (-x[1], x[0]))

    return dict(final_items)


def main():
    parser = argparse.ArgumentParser(description="Build curated English data.json from AOSP wordlist.")
    parser.add_argument("input_gz", type=Path, help="Path to en_US_wordlist.combined.gz")
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("app/src/main/assets/ime/dict/data.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--freq-reference",
        type=Path,
        default=None,
        help="Optional conversational frequency JSON (word -> 128..255) to blend with AOSP",
    )
    parser.add_argument("--max-words", type=int, default=50000)
    args = parser.parse_args()

    dictionary = build_dictionary(
        args.input_gz,
        max_words=args.max_words,
        freq_reference_path=args.freq_reference,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(dictionary, f, ensure_ascii=False, separators=(",", ":"))

    # Print summary stats
    total = len(dictionary)
    all_lower = sum(1 for w in dictionary if w.islower())
    all_upper = sum(1 for w in dictionary if is_all_caps_acronym(w))
    title_or_mixed = total - all_lower - all_upper
    by_len = collections.Counter(min(len(w), 6) for w in dictionary)
    print(f"Wrote {total} words to {args.output}")
    print(f"  all_lower={all_lower}, title/mixed={title_or_mixed}, all_caps_acronyms={all_upper}")
    print(f"  by_len={sorted(by_len.items())}")
    print(f"  freq range={min(dictionary.values())}..{max(dictionary.values())}")
    for sample in [
        "the", "and", "a", "I", "I'm", "I'll", "don't", "Mississippi", "Monday",
        "January", "March", "may", "America", "English", "Google", "iPhone",
        "Thanksgiving", "apple", "states", "abs", "ABS", "USA", "PDF", "API",
        "NASA", "NFL", "BBC", "OK", "okay", "app", "emoji", "zephyr", "lol", "LOL",
    ]:
        if sample in dictionary:
            print(f"    {sample!r}: {dictionary[sample]}")


if __name__ == "__main__":
    main()
