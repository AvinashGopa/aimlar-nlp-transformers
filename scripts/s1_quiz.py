"""Write results/s1_quiz.json: 15 multiple-choice questions for Session 1, text mining
(10 concept, 5 practical).

Practical questions take their numbers from results/s1_nb1_keys.json (run the notebook first:
python common/nbbuild.py s1), so they always match the executed notebook.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = json.loads((ROOT / "results" / "s1_nb1_keys.json").read_text())


def Q(q, options, answer, explain, level="concept"):
    assert len(options) == 4 and len(set(options)) == 4 and 0 <= answer < 4, q
    return {"q": q, "options": options, "answer": answer, "explain": explain, "level": level}


def n(x):
    """Keys may be strings with thousands separators; return a float."""
    return float(str(x).replace(",", ""))


concept = [
    Q("In a bag-of-words document–term matrix, what does one <b>row</b> stand for?",
      ["One word of the vocabulary",
       "One document, as counts of each vocabulary word",
       "One sentence, with the words kept in order",
       "One topic found by the model"], 1,
      "Rows are documents and columns are vocabulary terms; word order is thrown away, which is why it is called a bag."),
    Q("Removing stop words turns “variety is <b>not</b> resistant to blast” into “variety resistant blast”. What has gone wrong?",
      ["Nothing; stop words never carry meaning",
       "The stemmer cut “resistant” too short",
       "The tokeniser split “blast” into two parts",
       "The negation “not” was on the stop list, so the meaning flipped"], 3,
      "Standard stop lists include not, no and nor. Keep negations, or use bigrams such as “not resistant”, for text where they matter."),
    Q("A word appears in every document of a collection. What is its inverse document frequency in the plain form idf = log(N / df)?",
      ["0, so it adds nothing to the TF-IDF weight", "1", "log N", "It cannot be computed"], 0,
      "log(N/N) = log 1 = 0. scikit-learn adds 1 to every idf so that such words keep a small weight instead of zero."),
    Q("What does a stemmer such as Porter's do with “irrigated”, “irrigating” and “irrigation”?",
      ["Translates them into Kannada",
       "Replaces them with a synonym from a dictionary",
       "Cuts suffixes by rules so they share one stem such as “irrig”",
       "Removes them because they are stop words"], 2,
      "A stemmer chops endings by rule; the stem need not be a real word. A lemmatiser instead looks up the dictionary form."),
    Q("Why is cosine similarity, not the raw count of shared words, used to compare a short query with long abstracts?",
      ["Cosine ignores document length, so long abstracts are not favoured just for having more words",
       "Cosine works only on Kannada text",
       "Cosine counts how many stop words the two texts share",
       "Cosine needs no vocabulary"], 0,
      "Cosine compares the direction of the two vectors after dividing by their lengths."),
    Q("Zipf's law says that in a large text collection…",
      ["every word appears about equally often",
       "a few words are very frequent and most words are rare",
       "longer words are always more frequent",
       "the vocabulary stops growing after 1,000 documents"], 1,
      "Frequency falls roughly as 1/rank. A long tail of words seen once (hapax) is normal, which makes the matrix very sparse."),
    Q("A message classifier scores macro-F1 near 1.0 on a random train/test split but much lower when whole phrasing templates are held out. What is the most likely reason?",
      ["The model is under-fitted",
       "The test set is too large",
       "TF-IDF cannot handle more than two classes",
       "Near-duplicate phrasings leaked from training into the random test set"], 3,
      "With a random split the test messages are paraphrases the model has already seen. Holding out whole templates measures reading of new phrasing."),
    Q("Why do adjacent n-grams (bigrams such as “soil health”) help a bag-of-words model?",
      ["They keep a little word order, so phrases and negations survive",
       "They make the vocabulary smaller",
       "They remove the need for a test set",
       "They translate code-mixed text"], 0,
      "Bigrams like “not resistant” keep local order. The cost is a much larger and sparser vocabulary."),
    Q("Non-negative matrix factorisation (NMF) of a TF-IDF matrix gives each topic as…",
      ["a single document chosen at random",
       "a label typed in by an expert",
       "a set of non-negative word weights; the top words describe the topic",
       "a sentence written by a language model"], 2,
      "NMF writes the matrix as documents × topics times topics × words. Naming the topic from its top words is still the analyst's job."),
    Q("A classifier is told to answer only when its top probability is at least τ and to pass the rest to an expert. Raising τ usually…",
      ["raises both coverage and accuracy",
       "lowers coverage (fewer messages answered) but raises accuracy on those answered",
       "has no effect on coverage",
       "lowers accuracy on the answered messages"], 1,
      "This is the coverage–accuracy trade-off: the uncertain messages go to a person, so the answered ones are more often right."),
]

practical = [
    Q(f"In the notebook's cleaning ladder on the {K['n_q']} farmer messages, the vocabulary goes from "
      f"{K['voc0']} words (split on spaces) to {K['voc5']} words after lower-casing and removing punctuation, numbers and stop words, then stemming. "
      "About how large is the drop?",
      [f"About {round(K['voc_drop'] / 3)} %", f"About {K['voc_drop']} %",
       f"About {min(K['voc_drop'] * 2, 95)} %", "About 90 %"], 1,
      f"(1 − {K['voc5']}/{K['voc0']}) ≈ {K['voc_drop']} %. Each step merges word forms that the computer saw as different.",
      "practical"),
    Q(f"With the same TF-IDF + logistic-regression classifier, macro-F1 was {K['f1_random']} on a random split. "
      "What was it when whole phrasing templates were held out?",
      [f"{K['f1_random']}", "0.99", f"{K['f1_tpl']}", "0.05"], 2,
      f"It fell to {K['f1_tpl']}; the median similarity to the nearest training message fell from "
      f"{K['nn_random_med']} to {K['nn_tpl_med']}, showing the random test set was mostly paraphrases.",
      "practical"),
    Q(f"In the tiny four-document example, “blast” appears in 2 documents and “variety” in 1. "
      f"scikit-learn gives idf(blast) = {K['idf_blast']}. Which value is idf(variety)?",
      [f"{K['idf_blast'] / 2:.4f}", "1.0000", f"{K['idf_blast']:.4f}", f"{K['idf_variety']:.4f}"], 3,
      f"idf = ln((1 + 4)/(1 + df)) + 1, so ln(5/2) + 1 = {K['idf_variety']}. Rarer words get larger idf.",
      "practical"),
    Q(f"With the confidence threshold τ = {K['tau']} on the held-out-template test set, what share of messages did the model answer, "
      f"and how accurate was it on those?",
      [f"{K['cov_tpl']} % answered, {K['acc_tpl_tau']} % correct",
       f"{K['cov_rnd']} % answered, {K['acc_rnd']} % correct",
       f"100 % answered, {K['acc_all_tpl']} % correct",
       f"{K['cov_tpl']} % answered, {K['acc_rnd']} % correct"], 0,
      f"Answering everything gives {K['acc_all_tpl']} % accuracy; at τ = {K['tau']} it answers only {K['cov_tpl']} % "
      f"but gets {K['acc_tpl_tau']} % of those right. The rest go to an expert.",
      "practical"),
    Q(f"How many of the {K['n_abs']} abstracts mention “ragi”, compared with “finger millet”?",
      [f"ragi {K['n_finger']}, finger millet {K['n_ragi']}",
       f"ragi {K['n_ragi']}, finger millet {K['n_ragi']}",
       f"ragi 0, finger millet {K['n_finger']}",
       f"ragi {K['n_ragi']}, finger millet {K['n_finger']}"], 3,
      f"Only {K['n_ragi']} say ragi against {K['n_finger']} for finger millet, so a keyword search for one name misses most papers on the same crop.",
      "practical"),
]

QUIZ = concept + practical
assert len(QUIZ) == 15
pos = Counter(q["answer"] for q in QUIZ)
assert all(pos[i] >= 3 for i in range(4)), pos

out = ROOT / "results" / "s1_quiz.json"
out.write_text(json.dumps(QUIZ, ensure_ascii=False, indent=1))
print(f"wrote {out} ({len(QUIZ)} questions; answer positions {dict(sorted(pos.items()))})")
