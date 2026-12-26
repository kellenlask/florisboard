#!/usr/bin/env python3
"""
Build a compact English bundled bigram + conversational trigram model
(`app/src/main/assets/ime/dict/en_ngrams.txt`) from SymSpell's MIT-licensed
`frequency_bigramdictionary_en_243_342.txt` intersected with our curated
`data.json` vocabulary, plus everyday conversational contraction bigrams and
high-value conversational trigrams.

Output line format (UTF-8, tab-separated):
  # comment
  B\t<prev>\t<next1>:<score1>,<next2>:<score2>,...
  T\t<prevPrev> <prev>\t<next1>:<score1>,<next2>:<score2>,...

Where <score> is an integer in [1..100] representing quantized conditional
strength (mapped to modest log-likelihood boosts at runtime so bundled n-grams
break geometric ties without overriding deliberate swipes).

Usage:
  python3 utils/build_en_ngrams.py <path/to/symspell_bigrams.txt> \
      [-d app/src/main/assets/ime/dict/data.json] \
      [-o app/src/main/assets/ime/dict/en_ngrams.txt]
"""

import argparse
import collections
import json
import math
from pathlib import Path

# Web-boilerplate followers that appear disproportionately in Google Web 1T
# (e.g. "my products", "last updated", "our shipping", "more info", "next blog")
# and hurt natural texting suggestions.
WEB_NOISE_PAIRS = {
    ("my", "products"), ("my", "account"), ("my", "cart"), ("my", "basket"),
    ("our", "site"), ("our", "website"), ("our", "shipping"), ("our", "privacy"),
    ("our", "customers"), ("our", "clients"), ("our", "products"), ("our", "catalog"),
    ("last", "updated"), ("last", "modified"), ("last", "post"), ("last", "edited"),
    ("next", "blog"), ("next", "page"), ("next", "post"), ("next", "article"),
    ("more", "info"), ("more", "details"), ("more", "articles"), ("more", "links"),
    ("click", "here"), ("view", "all"), ("read", "more"), ("learn", "more"),
    ("sign", "in"), ("log", "in"), ("privacy", "policy"), ("terms", "of"),
    ("copyright", "notice"), ("all", "rights"),
}

# Conversational bigrams (especially contractions missing from SymSpell's
# apostrophe-stripped corpus, plus everyday texting pairs).
# Each follower list is ordered from strongest to weakest.
CONVERSATIONAL_BIGRAMS = {
    "i": ["will", "have", "am", "think", "can", "was", "would", "know", "want", "need", "don't", "just"],
    "i'm": ["going", "not", "sure", "so", "sorry", "here", "good", "just", "on", "ready", "still", "in"],
    "i'll": ["be", "let", "see", "check", "send", "get", "do", "call", "text", "bring", "have", "try"],
    "i've": ["been", "got", "had", "never", "always", "just", "seen", "heard", "done", "made"],
    "i'd": ["like", "love", "be", "rather", "have", "say", "prefer", "probably", "still"],
    "don't": ["know", "think", "want", "have", "need", "worry", "like", "see", "get", "care", "mind", "even"],
    "can't": ["wait", "believe", "do", "make", "find", "get", "see", "help", "even", "go", "remember", "tell"],
    "won't": ["be", "have", "work", "let", "do", "need", "get", "take", "even", "make"],
    "didn't": ["know", "see", "get", "have", "mean", "think", "want", "even", "realize", "work", "hear", "go"],
    "doesn't": ["work", "matter", "make", "have", "look", "seem", "mean", "even", "need", "sound"],
    "isn't": ["it", "that", "there", "going", "working", "even", "the", "a", "bad", "too"],
    "aren't": ["you", "we", "they", "going", "there", "any", "really", "too"],
    "wasn't": ["sure", "able", "going", "even", "there", "that", "expecting", "ready"],
    "weren't": ["you", "we", "they", "able", "sure", "there", "going"],
    "haven't": ["seen", "been", "had", "heard", "got", "tried", "checked", "done", "made", "finished"],
    "hasn't": ["been", "come", "happened", "worked", "changed", "started", "arrived"],
    "wouldn't": ["be", "have", "want", "mind", "say", "know", "work", "even"],
    "couldn't": ["be", "find", "get", "make", "sleep", "help", "believe", "see", "do"],
    "shouldn't": ["be", "have", "take", "need", "do", "worry"],
    "it's": ["a", "not", "the", "been", "going", "just", "so", "really", "all", "good", "fine", "great"],
    "that's": ["a", "the", "not", "what", "why", "great", "good", "awesome", "so", "true", "fine", "cool"],
    "there's": ["a", "no", "not", "still", "always", "some", "nothing", "something", "one"],
    "what's": ["up", "going", "the", "your", "new", "wrong", "happening", "good"],
    "who's": ["going", "there", "coming", "that", "this", "in"],
    "where's": ["the", "my", "your", "that", "everyone"],
    "how's": ["it", "your", "the", "everything", "that", "work"],
    "let's": ["go", "do", "see", "get", "make", "try", "talk", "meet", "check", "eat", "grab", "plan"],
    "we're": ["going", "not", "still", "good", "all", "getting", "just", "here", "ready", "on"],
    "we'll": ["be", "see", "get", "have", "do", "figure", "make", "let", "check", "talk"],
    "we've": ["been", "got", "had", "never", "already", "just", "seen", "done"],
    "you're": ["welcome", "right", "so", "not", "going", "the", "all", "good", "doing", "ready", "free"],
    "you'll": ["be", "have", "need", "get", "see", "find", "want", "love"],
    "you've": ["been", "got", "had", "seen", "never", "already", "done"],
    "they're": ["not", "going", "all", "still", "just", "so", "here", "really", "good"],
    "they'll": ["be", "have", "get", "send", "let", "need", "do"],
    "he's": ["not", "going", "a", "been", "just", "really", "still", "here", "so", "good"],
    "she's": ["not", "going", "a", "been", "just", "really", "still", "here", "so", "good"],
    "my": ["phone", "name", "home", "house", "friend", "friends", "work", "family", "way", "car", "own", "life"],
    "our": ["team", "home", "house", "new", "best", "way", "time", "plan", "own", "family", "place", "trip"],
    "in": ["the", "a", "our", "my", "your", "this", "that", "front", "case", "time", "person", "touch"],
    "he": ["was", "had", "is", "said", "would", "has", "did", "can", "will", "could", "just", "got"],
    "she": ["was", "had", "is", "said", "would", "has", "did", "can", "will", "could", "just", "got"],
    "thank": ["you", "god", "goodness", "everyone", "them", "him", "her", "all"],
    "thanks": ["for", "so", "again", "a", "everyone", "man", "buddy"],
    "good": ["morning", "night", "luck", "idea", "point", "thing", "to", "for", "news", "time", "job", "question"],
    "happy": ["birthday", "to", "new", "with", "for", "holidays", "friday", "weekend", "hour"],
    "merry": ["christmas"],
    "sounds": ["good", "great", "like", "awesome", "fun", "cool", "familiar", "right"],
    "no": ["problem", "worries", "way", "one", "idea", "need", "more", "longer", "doubt", "rush"],
    "pretty": ["good", "much", "sure", "well", "cool", "nice", "fast", "close", "easy", "bad"],
    "right": ["now", "here", "there", "away", "back", "on", "to", "about", "next"],
    "last": ["night", "week", "year", "month", "time", "weekend", "minute", "few", "two"],
    "next": ["week", "time", "year", "month", "weekend", "day", "to", "door", "step"],
    "this": ["morning", "weekend", "week", "afternoon", "evening", "year", "month", "is", "one", "time", "way"],
}

# High-value everyday conversational trigrams: (w1, w2) -> ordered list of next words
CONVERSATIONAL_TRIGRAMS = {
    ("i", "don't"): ["know", "think", "want", "have", "need", "mind", "care", "see"],
    ("i", "can't"): ["wait", "believe", "make", "find", "get", "even", "remember"],
    ("i", "didn't"): ["know", "see", "get", "mean", "think", "realize", "have"],
    ("i", "won't"): ["be", "have", "need", "make", "get"],
    ("i", "haven't"): ["seen", "been", "had", "heard", "checked", "tried"],
    ("i", "will"): ["be", "let", "send", "check", "get", "call", "text", "see"],
    ("i", "would"): ["like", "love", "be", "say", "rather", "prefer"],
    ("i", "have"): ["to", "a", "been", "some", "no", "not", "an"],
    ("i", "need"): ["to", "a", "some", "more", "help", "your"],
    ("i", "want"): ["to", "a", "some", "you", "it", "that"],
    ("i", "was"): ["just", "going", "thinking", "trying", "wondering", "hoping", "about"],
    ("i", "am"): ["going", "not", "so", "just", "here", "on", "in", "ready"],
    ("i", "think"): ["it", "i", "we", "you", "that", "so", "they", "it's"],
    ("i", "just"): ["wanted", "got", "saw", "finished", "sent", "made", "need", "had"],
    ("i", "know"): ["you", "it", "what", "that", "how", "right", "i"],
    ("i", "hope"): ["you", "it", "so", "we", "that", "everything", "they"],
    ("i", "guess"): ["so", "i", "it", "we", "you", "that"],
    ("i", "mean"): ["i", "it", "it's", "that", "you", "we"],
    ("i'm", "not"): ["sure", "going", "really", "even", "trying", "ready", "free"],
    ("i'm", "so"): ["sorry", "glad", "happy", "excited", "tired", "proud", "grateful"],
    ("i'm", "going"): ["to", "home", "out", "back", "now"],
    ("i'm", "on"): ["my", "the"],
    ("i'll", "be"): ["there", "right", "back", "home", "in", "able", "ready", "sure"],
    ("i'll", "let"): ["you", "him", "her", "them", "everyone"],
    ("i'll", "see"): ["you", "what", "if"],
    ("on", "my"): ["way", "phone", "own", "mind", "list", "side"],
    ("on", "the"): ["way", "phone", "other", "same", "table", "weekend", "road", "list"],
    ("in", "the"): ["morning", "middle", "same", "first", "end", "house", "car", "office", "world"],
    ("at", "the"): ["moment", "same", "end", "time", "house", "office", "store", "airport"],
    ("for", "the"): ["first", "next", "last", "rest", "best", "weekend", "day", "record"],
    ("to", "the"): ["store", "house", "office", "airport", "gym", "park", "point", "next"],
    ("from", "the"): ["airport", "store", "office", "start", "beginning", "house"],
    ("over", "the"): ["weekend", "phone", "years", "last", "next", "past"],
    ("by", "the"): ["way", "time", "end", "way"],
    ("in", "front"): ["of"],
    ("in", "case"): ["you", "we", "i", "it", "anyone"],
    ("in", "a"): ["few", "minute", "second", "bit", "little", "while", "couple", "row"],
    ("for", "a"): ["while", "few", "bit", "second", "minute", "couple", "long", "little"],
    ("a", "lot"): ["of", "more", "better", "easier", "faster"],
    ("a", "few"): ["minutes", "days", "weeks", "hours", "things", "more", "times", "seconds"],
    ("a", "little"): ["bit", "more", "while", "late", "early", "better", "too"],
    ("a", "couple"): ["of", "more"],
    ("out", "of"): ["the", "here", "time", "town", "work", "control", "nowhere", "my"],
    ("one", "of"): ["the", "my", "our", "those", "them", "these"],
    ("some", "of"): ["the", "my", "our", "them", "those", "these"],
    ("most", "of"): ["the", "us", "them", "my", "time"],
    ("all", "of"): ["the", "us", "them", "this", "that", "my", "a"],
    ("part", "of"): ["the", "it", "my", "our", "this"],
    ("kind", "of"): ["like", "a", "weird", "thing", "stuff"],
    ("sort", "of"): ["thing", "like", "a"],
    ("let", "me"): ["know", "see", "check", "get", "go", "think", "try", "help"],
    ("let", "us"): ["know", "see", "go"],
    ("let", "you"): ["know", "go", "in"],
    ("see", "you"): ["soon", "tomorrow", "later", "then", "there", "guys", "tonight", "next"],
    ("talk", "to"): ["you", "him", "her", "them", "me"],
    ("get", "back"): ["to", "home", "in", "from", "on"],
    ("back", "to"): ["you", "the", "work", "home", "sleep", "normal", "me"],
    ("looking", "forward"): ["to"],
    ("as", "soon"): ["as"],
    ("as", "well"): ["as"],
    ("as", "far"): ["as"],
    ("as", "long"): ["as"],
    ("as", "much"): ["as"],
    ("so", "far"): ["so", "i", "it", "we"],
    ("so", "much"): ["for", "better", "more", "fun", "easier"],
    ("too", "much"): ["time", "work", "of"],
    ("thank", "you"): ["so", "for", "very", "both", "all", "again"],
    ("thanks", "for"): ["the", "your", "letting", "sending", "helping", "reaching", "sharing", "coming"],
    ("thanks", "so"): ["much"],
    ("sorry", "for"): ["the", "being", "missing", "taking"],
    ("sorry", "to"): ["hear", "bother", "keep", "miss"],
    ("sorry", "about"): ["that", "the", "this"],
    ("happy", "to"): ["help", "see", "hear", "go", "be"],
    ("glad", "to"): ["hear", "help", "see", "be"],
    ("good", "to"): ["know", "see", "hear", "go", "be", "have"],
    ("nice", "to"): ["meet", "see", "have", "hear", "know"],
    ("great", "to"): ["hear", "see", "meet", "have", "know"],
    ("have", "a"): ["good", "great", "nice", "safe", "wonderful", "fun", "happy", "quick"],
    ("have", "to"): ["go", "be", "do", "get", "work", "wait", "make", "see"],
    ("going", "to"): ["be", "go", "do", "get", "have", "make", "take", "try", "see"],
    ("want", "to"): ["go", "be", "do", "see", "get", "make", "know", "try", "come"],
    ("need", "to"): ["be", "get", "do", "go", "make", "check", "talk", "know", "find"],
    ("trying", "to"): ["get", "find", "make", "do", "figure", "see", "go", "be"],
    ("able", "to"): ["get", "make", "do", "go", "see", "come", "find", "help"],
    ("supposed", "to"): ["be", "do", "go", "get", "have"],
    ("about", "to"): ["go", "leave", "start", "get", "head", "eat"],
    ("ready", "to"): ["go", "start", "leave", "head", "eat"],
    ("used", "to"): ["be", "have", "go", "it", "the", "do"],
    ("make", "sure"): ["you", "to", "it", "we", "that", "everything", "they"],
    ("figure", "out"): ["how", "what", "if", "where", "why", "the"],
    ("find", "out"): ["what", "if", "how", "when", "where", "who"],
    ("check", "out"): ["the", "this", "my", "that"],
    ("pick", "up"): ["the", "some", "a", "my", "our"],
    ("work", "on"): ["the", "it", "this", "that", "my"],
    ("waiting", "for"): ["you", "the", "a", "my", "them", "it"],
    ("looking", "for"): ["a", "the", "some", "something", "someone"],
    ("what", "do"): ["you", "we", "they", "i"],
    ("what", "are"): ["you", "we", "they", "the"],
    ("what", "is"): ["the", "your", "that", "this", "going", "it"],
    ("where", "are"): ["you", "we", "they", "the"],
    ("when", "are"): ["you", "we", "they"],
    ("how", "are"): ["you", "things", "they", "we"],
    ("how", "do"): ["you", "i", "we", "they"],
    ("how", "much"): ["is", "does", "time", "more", "do", "did"],
    ("how", "many"): ["people", "times", "days", "hours", "minutes", "more"],
    ("how", "long"): ["will", "does", "is", "did", "have", "until"],
    ("are", "you"): ["going", "sure", "free", "ready", "still", "doing", "available", "coming"],
    ("do", "you"): ["want", "know", "have", "think", "need", "like", "mind", "remember"],
    ("did", "you"): ["get", "see", "know", "hear", "have", "go", "find", "make"],
    ("have", "you"): ["been", "seen", "heard", "tried", "got", "had", "checked"],
    ("can", "you"): ["please", "send", "tell", "help", "check", "come", "get", "let"],
    ("could", "you"): ["please", "send", "tell", "help", "check", "let", "give"],
    ("would", "you"): ["like", "mind", "be", "want", "rather"],
    ("will", "you"): ["be", "come", "help", "send", "have", "get"],
    ("we", "can"): ["go", "do", "get", "meet", "talk", "try", "always", "just"],
    ("we", "should"): ["go", "do", "get", "meet", "try", "be", "probably"],
    ("we", "need"): ["to", "a", "some", "more"],
    ("we", "have"): ["to", "a", "some", "been", "no"],
    ("we", "are"): ["going", "still", "all", "ready", "good", "here", "on"],
    ("you", "can"): ["get", "see", "use", "find", "do", "go", "always", "just"],
    ("you", "should"): ["be", "try", "get", "go", "see", "check", "come"],
    ("you", "need"): ["to", "a", "some", "anything", "help", "more"],
    ("you", "have"): ["to", "a", "any", "been", "time", "some"],
    ("you", "are"): ["welcome", "the", "so", "right", "going", "good", "all"],
    ("it", "was"): ["a", "so", "great", "good", "really", "just", "nice", "fun"],
    ("it", "is"): ["a", "not", "the", "so", "really", "just", "good", "great"],
    ("this", "is"): ["a", "the", "my", "so", "great", "really", "what", "awesome"],
    ("that", "is"): ["a", "the", "so", "great", "really", "what", "true", "why"],
    ("that", "would"): ["be", "have", "make", "work"],
    ("that", "sounds"): ["good", "great", "awesome", "like", "fun", "cool"],
    ("sounds", "good"): ["to", "see"],
    ("don't", "worry"): ["about", "it"],
    ("no", "problem"): ["at", "let", "just"],
    ("no", "worries"): ["at", "just", "let"],
    ("take", "care"): ["of"],
    ("all", "the"): ["time", "way", "best", "things", "people", "same"],
    ("at", "least"): ["a", "one", "two", "we", "it", "i"],
    ("of", "course"): ["i", "you", "it", "we", "not"],
    ("up", "to"): ["you", "the", "me", "date"],
    ("next", "to"): ["the", "me", "you", "each"],
    ("right", "now"): ["i", "and", "is", "but", "so"],
    ("what's", "going"): ["on"],
    ("how's", "it"): ["going"],
    ("go", "to"): ["sleep", "bed", "work", "school", "the", "lunch", "dinner"],
    ("went", "to"): ["sleep", "bed", "work", "school", "the"],
    ("come", "over"): ["to", "and", "for", "later", "tonight"],
    ("come", "back"): ["to", "home", "later", "soon"],
    ("at", "home"): ["with", "and", "right", "now"],
    ("at", "work"): ["right", "and", "today", "now"],
    ("more", "than"): ["a", "one", "enough", "happy", "that", "half", "anything"],
    ("better", "than"): ["the", "nothing", "before", "expected", "ever", "i"],
    ("rather", "than"): ["the", "a", "just", "going", "waiting"],
    ("other", "than"): ["that", "the", "a", "this"],
    ("there", "is"): ["a", "no", "not", "still", "something", "nothing", "one"],
    ("there", "are"): ["a", "no", "some", "so", "two", "many", "still"],
    ("there", "was"): ["a", "no", "nothing", "something", "an", "still"],
}


def build_ngrams(
    symspell_path: Path,
    dict_path: Path,
    max_contexts: int = 8000,
    max_followers: int = 12,
    min_pair_count: int = 800_000,
) -> tuple[dict[str, list[tuple[str, int]]], dict[tuple[str, str], list[tuple[str, int]]]]:
    with dict_path.open("r", encoding="utf-8") as f:
        raw_vocab = json.load(f)

    # Filter out demoted all-caps acronyms (freq <= 145) from bundled n-gram followers
    # so bundled n-grams never accidentally promote unlearned acronyms.
    vocab_lower = set()
    allowed_follower = set()
    for w, freq in raw_vocab.items():
        wl = w.lower()
        vocab_lower.add(wl)
        letters = [c for c in w if c.isalpha()]
        is_acronym = len(letters) >= 2 and all(c.isupper() for c in letters)
        if not (is_acronym and freq <= 145):
            allowed_follower.add(wl)

    raw_bigrams: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    with symspell_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            w1, w2 = parts[0].lower(), parts[1].lower()
            cnt = int(parts[2])
            if cnt < min_pair_count:
                continue
            if w1 not in vocab_lower or w2 not in allowed_follower:
                continue
            if (w1, w2) in WEB_NOISE_PAIRS:
                continue
            # Avoid noisy self-repetition pairs like "the the", "and and"
            if w1 == w2:
                continue
            raw_bigrams[w1].append((w2, cnt))

    # Rank contexts by total outgoing frequency and keep top max_contexts
    context_totals = []
    for w1, followers in raw_bigrams.items():
        followers.sort(key=lambda x: -x[1])
        total = sum(c for _, c in followers)
        context_totals.append((total, w1))
    context_totals.sort(reverse=True)

    kept_contexts = {w1 for _, w1 in context_totals[:max_contexts]}
    kept_contexts.update(CONVERSATIONAL_BIGRAMS.keys())

    final_bigrams: dict[str, list[tuple[str, int]]] = {}
    for w1 in sorted(kept_contexts):
        followers = raw_bigrams.get(w1, [])
        total = sum(c for _, c in followers) if followers else 0

        scored: dict[str, int] = {}
        if followers and total > 0:
            top_log = math.log1p(followers[0][1])
            for w2, cnt in followers[:max_followers]:
                # Combine conditional probability and log-count so both high-P(w2|w1)
                # collocations ("credit -> card") and strong function pairs ("more -> than") score well.
                cond_p = cnt / float(total)
                rel_log = math.log1p(cnt) / top_log if top_log > 0 else 0.0
                raw_score = 0.55 * rel_log + 0.45 * math.sqrt(cond_p)
                q = max(10, min(95, int(round(raw_score * 95))))
                scored[w2] = q

        # Merge conversational bigram overrides (ensures contractions and texting phrases rank naturally)
        conv = CONVERSATIONAL_BIGRAMS.get(w1)
        if conv:
            n = len(conv)
            for idx, w2 in enumerate(conv):
                if w2 not in allowed_follower:
                    continue
                t = 1.0 - (idx / float(max(1, n - 1))) if n > 1 else 1.0
                q = int(round(45 + t * 55))  # 100 down to 45
                scored[w2] = max(scored.get(w2, 0), q)

        if scored:
            top_items = sorted(scored.items(), key=lambda x: (-x[1], x[0]))[:max_followers]
            final_bigrams[w1] = top_items

    final_trigrams: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for (w1, w2), followers in sorted(CONVERSATIONAL_TRIGRAMS.items()):
        if w1 not in vocab_lower or w2 not in vocab_lower:
            continue
        valid = []
        seen = set()
        for f in followers:
            if f in allowed_follower and f not in seen:
                seen.add(f)
                valid.append(f)
        if not valid:
            continue
        n = len(valid)
        items = []
        for idx, w3 in enumerate(valid):
            t = 1.0 - (idx / float(max(1, n - 1))) if n > 1 else 1.0
            q = int(round(45 + t * 55))
            items.append((w3, q))
        final_trigrams[(w1, w2)] = items

    return final_bigrams, final_trigrams


def main():
    parser = argparse.ArgumentParser(description="Build compact English bundled n-gram model.")
    parser.add_argument("symspell_bigrams", type=Path, help="Path to frequency_bigramdictionary_en_243_342.txt")
    parser.add_argument("-d", "--dict", type=Path, default=Path("app/src/main/assets/ime/dict/data.json"))
    parser.add_argument("-o", "--output", type=Path, default=Path("app/src/main/assets/ime/dict/en_ngrams.txt"))
    parser.add_argument("--max-contexts", type=int, default=8000)
    parser.add_argument("--max-followers", type=int, default=12)
    args = parser.parse_args()

    bigrams, trigrams = build_ngrams(
        symspell_path=args.symspell_bigrams,
        dict_path=args.dict,
        max_contexts=args.max_contexts,
        max_followers=args.max_followers,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total_b_edges = 0
    total_t_edges = 0
    with args.output.open("w", encoding="utf-8") as f:
        f.write("# KBoard bundled English n-gram model (bigrams + conversational trigrams)\n")
        for w1, items in bigrams.items():
            encoded = ",".join(f"{w2}:{q}" for w2, q in items)
            f.write(f"B\t{w1}\t{encoded}\n")
            total_b_edges += len(items)
        for (w1, w2), items in trigrams.items():
            encoded = ",".join(f"{w3}:{q}" for w3, q in items)
            f.write(f"T\t{w1} {w2}\t{encoded}\n")
            total_t_edges += len(items)

    size_kb = args.output.stat().st_size / 1024.0
    print(f"Wrote {args.output} ({size_kb:.1f} KB)")
    print(f"  Bigrams:  {len(bigrams)} contexts, {total_b_edges} edges")
    print(f"  Trigrams: {len(trigrams)} contexts, {total_t_edges} edges")


if __name__ == "__main__":
    main()
