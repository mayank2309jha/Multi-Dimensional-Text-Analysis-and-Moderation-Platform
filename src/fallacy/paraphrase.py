"""Structure-preserving paraphrase generation for the robustness test (Phase 5).

Swaps only content words (same NOUN/PROPN/ADJ + entity categories as
structure.py's masking) for WordNet synonyms or fixed-pool entity
substitutes, leaving connectives, quantifiers, negation, and verb structure
untouched. This is the mitigation for the risk flagged earlier: a naive
paraphraser could accidentally change whether the fallacy is actually
present, so this reuses the exact same content/structure split as Phase 3
rather than an unconstrained LLM rewrite, to keep the logical form intact
by construction.
"""
import random

from nltk.corpus import wordnet as wn

from src.fallacy.structure import get_nlp

ENTITY_SUBSTITUTES = {
    "PERSON": ["Alex", "Priya", "Jordan", "Wei", "Fatima", "Diego", "Sam", "Nina"],
    "GPE": ["Brazil", "Kenya", "Norway", "Vietnam", "Peru", "Poland", "Malaysia"],
    "ORG": ["Acme Corp", "Globex", "Initech", "Umbrella Inc", "Stark Industries"],
    "NORP": ["Canadians", "Brazilians", "Kenyans", "Norwegians", "Peruvians"],
}

_POS_MAP = {"NOUN": wn.NOUN, "ADJ": wn.ADJ}


def _wordnet_synonym(lemma, spacy_pos, rng):
    """Only the first (most frequent) WordNet sense -- pooling synonyms
    across all senses picks up unrelated meanings (e.g. "good" -> "ripe",
    "bad" -> "regretful"), which would corrupt the paraphrase's meaning
    rather than preserve it."""
    wn_pos = _POS_MAP.get(spacy_pos)
    if wn_pos is None:
        return None
    synsets = wn.synsets(lemma, pos=wn_pos)
    if not synsets:
        return None
    candidates = []
    for lemma_obj in synsets[0].lemmas():
        name = lemma_obj.name().replace("_", " ")
        if name.lower() != lemma.lower() and " " not in name:
            candidates.append(name)
    if not candidates:
        return None
    return rng.choice(sorted(candidates))


def _entity_substitute(ent_label, original_text, rng):
    pool = ENTITY_SUBSTITUTES.get(ent_label)
    if not pool:
        return None
    choices = [c for c in pool if c.lower() != original_text.lower()]
    return rng.choice(choices) if choices else None


def paraphrase_structure_preserving(text: str, nlp=None, seed=None) -> str:
    nlp = nlp or get_nlp()
    rng = random.Random(seed)
    doc = nlp(text)

    replacements = {}  # key (lowercased original) -> replacement, so repeats stay consistent
    masked_token_idx = set()
    spans = []

    for ent in doc.ents:
        spans.append((ent.start_char, ent.end_char, ent.text, ent.label_))
        for tok in ent:
            masked_token_idx.add(tok.i)

    for tok in doc:
        if tok.i in masked_token_idx:
            continue
        # Singular common nouns (NN) and base/comparative/superlative
        # adjectives only -- plural nouns (NNS) and unmasked proper nouns are
        # skipped rather than replaced, since WordNet gives the singular
        # lemma and crude pluralization ("buffoon" for "clowns") breaks
        # grammatical agreement.
        if tok.pos_ == "NOUN" and tok.tag_ == "NN" and not tok.is_stop:
            spans.append((tok.idx, tok.idx + len(tok.text), tok.text, "NOUN"))
        elif tok.pos_ == "ADJ" and not tok.is_stop:
            spans.append((tok.idx, tok.idx + len(tok.text), tok.text, "ADJ"))

    spans.sort(key=lambda s: s[0])

    for _, _, span_text, tag in spans:
        key = span_text.lower()
        if key not in replacements:
            if tag in ENTITY_SUBSTITUTES:
                repl = _entity_substitute(tag, span_text, rng)
            else:
                repl = _wordnet_synonym(span_text, tag, rng)
            replacements[key] = repl if repl else span_text

    covered_char_ranges = [(s, e) for s, e, _, _ in spans]

    # Second pass: spaCy's NER doesn't always tag every repeated mention of
    # the same entity consistently within one doc (e.g. "Hummers" caught as
    # PERSON once but missed the second time). Re-scan every token and apply
    # the same replacement to any exact text match, so repeated mentions --
    # which matter most for circular-reasoning cases -- stay paired.
    final_spans = [(s, e, replacements[span_text.lower()]) for s, e, span_text, _ in spans]
    for tok in doc:
        if any(s <= tok.idx < e for s, e in covered_char_ranges):
            continue
        key = tok.text.lower()
        if key in replacements:
            final_spans.append((tok.idx, tok.idx + len(tok.text), replacements[key]))

    final_spans.sort(key=lambda s: s[0])

    out = []
    cursor = 0
    for start, end, replacement in final_spans:
        if start < cursor:
            continue
        out.append(text[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def generate_paraphrases(texts, seed=42):
    nlp = get_nlp()
    return [paraphrase_structure_preserving(t, nlp=nlp, seed=seed + i) for i, t in enumerate(texts)]
