"""Structure distillation: strip topic-specific content from argument text,
keeping only the logical skeleton (connectives, quantifiers, negation,
predicate structure).

Simplified stand-in for the coreference+Sentence-BERT paraphrase-span
pipeline in Jin et al. 2022 ("Distilling Structure from Content"). Their
version identifies coreferent spans via CoreNLP + SBERT similarity and masks
them uniformly; this version approximates the same idea with spaCy NER +
POS tagging plus lemma-based repeat detection (a poor man's coreference: two
mentions get the same mask token if they share a lowercased lemma, not if
they're found to corefer). Content words (entities, proper nouns, common
nouns, adjectives, numbers) are masked; structural words (connectives,
quantifiers, negation, verbs, determiners) are preserved, since those are
what carry the argument's logical form.

Example: "Jack is a good athlete. Jack comes from Canada. Therefore, all
Canadians are good athletes." ->
"[MSK1] is a [MSK2]. [MSK1] comes from [MSK3]. Therefore, all [MSK3] are [MSK2]."
"""
import spacy

CONTENT_POS = {"NOUN", "PROPN", "ADJ", "NUM"}

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _span_key(span_text):
    return span_text.lower().strip()


def distill_structure(text: str, nlp=None) -> str:
    nlp = nlp or get_nlp()
    doc = nlp(text)

    # Collect maskable spans: named entities first (multi-token), then
    # remaining content-POS tokens not already covered by an entity.
    masked_token_idx = set()
    spans = []  # (start_char, end_char, key)

    for ent in doc.ents:
        spans.append((ent.start_char, ent.end_char, _span_key(ent.text)))
        for tok in ent:
            masked_token_idx.add(tok.i)

    for tok in doc:
        if tok.i in masked_token_idx:
            continue
        if tok.pos_ in CONTENT_POS and not tok.is_stop:
            key = _span_key(tok.lemma_)
            spans.append((tok.idx, tok.idx + len(tok.text), key))

    spans.sort(key=lambda s: s[0])

    key_to_mask = {}
    next_id = 1
    for _, _, key in spans:
        if key not in key_to_mask:
            key_to_mask[key] = f"[MSK{next_id}]"
            next_id += 1

    # Rebuild text left to right, replacing each span with its mask token.
    out = []
    cursor = 0
    for start, end, key in spans:
        if start < cursor:
            continue  # overlapping span (shouldn't happen given entity-first ordering), skip
        out.append(text[cursor:start])
        out.append(key_to_mask[key])
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def distill_dataframe(df, text_col="text", nlp=None):
    nlp = nlp or get_nlp()
    df = df.copy()
    df[text_col] = [distill_structure(t, nlp) for t in df[text_col].tolist()]
    return df
