"""Case studies (s3): write results/s3_quiz.json (10 questions, simple to medium) from the executed notebooks' keys.

    python scripts/s3_quiz.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K1, K2, K3 = (json.loads((ROOT / "results" / f"s3_nb{n}_keys.json").read_text()) for n in (1, 2, 3))


def q(text, options, answer, explain, level="concept"):
    assert len(options) == 4 and 0 <= answer < 4
    return {"q": text, "options": options, "answer": answer, "explain": explain, "level": level}


QUIZ = [
    q("A helpline classifier scores very high on a random split of its messages but much lower on messages written with phrasing it has never seen. What is the most likely reason?",
      ["The model is too small", "Near-duplicate phrasings ended up in both the training and the test set (leakage)",
       "Macro-F1 is the wrong metric", "The test set is too large"], 1,
      "A random split puts different wordings of the same template on both sides, so the model is tested on near-copies. Holding out whole templates gives the honest score."),
    q(f"In Case 1, the same TF-IDF model scored macro-F1 {K1['f1_random']} on a random split. What did it score on the template-held-out split?",
      [str(K1["f1_honest"]), str(K1["f1_random"]), "0.14", "1.00"], 0,
      f"{K1['f1_honest']} on unseen phrasing: {K1['shared_tpl']} % of the random test messages shared a template with training.", "practical"),
    q("Why do the case studies report macro-F1 rather than accuracy alone?",
      ["Macro-F1 is always higher", "Macro-F1 gives every class equal weight, so a neglected desk pulls the score down",
       "Accuracy cannot be computed for 7 classes", "Macro-F1 does not need a test set"], 1,
      "Macro-F1 averages the F1 of each class. A desk the model ignores (TF-IDF's F1 on the scheme desk was very low) is visible in macro-F1 but can hide in accuracy."),
    q("Which system was best for helpline triage on unseen phrasing in Case 1?",
      ["Fine-tuned DistilBERT", "TF-IDF + logistic regression", "bge sentence embeddings + logistic regression", "Zero-shot NLI"], 2,
      f"bge + logistic regression reached macro-F1 {K1['bge_lr_f1']}; fine-tuning DistilBERT on only {K1['n_train']} repetitive messages reached {K1['ft_f1']}.", "practical"),
    q("A confidence threshold τ is raised from 0.2 to 0.6. What usually happens?",
      ["More messages are routed automatically, with higher accuracy", "Fewer messages are routed automatically, and those routed are more often correct",
       "Nothing changes", "All messages go to a person"], 1,
      "Coverage falls and the accuracy of the routed messages rises; the rest are read by a person. The threshold should be chosen on training data, not on the test set."),
    q("Where should the threshold τ be chosen?",
      ["On the test set, to get the best test score", "On out-of-fold predictions for the training data, then checked once on the test set",
       "At 0.5, always", "By the model itself"], 1,
      "Choosing τ on the test set is leakage. Case 1 used cross-validation over templates on the training messages."),
    q("A researcher searches 960 abstracts for 'ragi for diabetic patients'. Why can meaning-based (embedding) search find relevant papers that keyword search misses?",
      ["It reads the full papers", "It matches meaning, so papers saying 'finger millet' and 'diabetes' rank high without the query's exact words",
       "It ignores the abstracts' titles", "It only returns recent papers"], 1,
      f"In Case 2, {K2['nw_ragi']} of the top 10 meaning hits contained none of the query words; the two top-10 lists shared only {K2['ov_ragi']} paper(s)."),
    q("In Case 2, what does the topic column of the abstracts file mean?",
      ["An expert's label of the paper's subject", "The search query that found the paper", "The journal's subject category", "A cluster found by k-means"], 1,
      "The topic is the search query, not an expert label; queries overlap, so a millet pest paper may sit under 'millets'."),
    q("In a RAG system, what is the purpose of refusing when the best retrieval score is below a threshold?",
      ["To save electricity", "To avoid answering from unrelated sources when the collection has nothing relevant",
       "To make answers shorter", "To translate the answer"], 1,
      f"The market-price question in Case 3 scored only {K3['best_q3']} (< 0.60) and was refused; with the rule switched off, the model answered from unrelated pest-management papers.", "practical"),
    q("Which statement about retrieval-augmented generation is correct?",
      ["RAG removes hallucination completely", "RAG reduces hallucination when the sources contain the answer, but answers still need checking",
       "RAG makes citations unnecessary", "RAG works only with very large models"], 1,
      "The generator is only as reliable as the retrieved context; even with sources, the small model in Case 3 cited sources that did not exist and summarised off-topic papers."),
]

# move the correct option to a varying position (swap), so the answer is not always the same letter
for _x, _pos in zip(QUIZ, [3, 0, 2, 1, 2, 0, 3, 1, 0, 2]):
    _o = _x["options"]
    _o[_x["answer"]], _o[_pos] = _o[_pos], _o[_x["answer"]]
    _x["answer"] = _pos

if __name__ == "__main__":
    out = ROOT / "results" / "s3_quiz.json"
    out.write_text(json.dumps(QUIZ, indent=1, ensure_ascii=False))
    print(f"{out}: {len(QUIZ)} questions, {sum(x['level'] == 'practical' for x in QUIZ)} practical")
