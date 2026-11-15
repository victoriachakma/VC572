import os
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
 
HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
os.makedirs(MEDIA, exist_ok=True)
DATA = os.path.join(HERE, "all_sentiment_shuffled.txt")
 
 
# helper functions
 
def read_documents(doc_file):
    # one review per line -- topic, polarity, document id, tokens
    docs, labels = [], []
    with open(doc_file, encoding="utf-8") as f:
        for line in f:
            words = line.strip().split()
            if len(words) < 3:              # skip blank / malformed lines
                continue
            docs.append(words[3:])
            labels.append(words[1])
    return docs, labels
 
 
def split_data(docs, labels, frac=0.80):
    # handout's split -- first 80% for training, rest for evaluation
    k = int(frac * len(docs))
    return docs[:k], labels[:k], docs[k:], labels[k:]
 
 
# part 1: estimating the parameters
 
def train_nb(documents, labels, alpha=1.0):
    classes = sorted(set(labels))
    n_docs = Counter(labels)
    word_counts = {c: Counter() for c in classes}
    for doc, c in zip(documents, labels):
        word_counts[c].update(doc)
    vocab = set().union(*word_counts.values())
    V = len(vocab) + 1                          # +1 reserves one slot for "any unseen word"
 
    log_prior, log_lik, log_unseen = {}, {}, {}
    for c in classes:
        total = sum(word_counts[c].values())
        denom = np.log(total + alpha * V)
        log_prior[c] = np.log(n_docs[c] / len(labels))
        log_lik[c] = {w: np.log(word_counts[c][w] + alpha) - denom for w in vocab}
        log_unseen[c] = np.log(alpha) - denom   # same formula with a count of 0
    return {"classes": classes, "alpha": alpha, "vocab_size": len(vocab),
            "log_prior": log_prior, "log_lik": log_lik, "log_unseen": log_unseen,
            "word_counts": word_counts}
 
 
def score_doc_label(document, label, model):
    ll, unseen = model["log_lik"][label], model["log_unseen"][label]
    return model["log_prior"][label] + sum(ll.get(w, unseen) for w in document)
 
 
# part 2: classifying and evaluating
 
def classify_nb(document, model):
    # pick label with highest joint log probability
    return max(model["classes"], key=lambda c: score_doc_label(document, c, model))
 
 
def classify_documents(docs, model):
    return [classify_nb(d, model) for d in docs]
 
 
def accuracy(true_labels, guessed_labels):
    assert len(true_labels) == len(guessed_labels) and len(true_labels) > 0
    return sum(t == g for t, g in zip(true_labels, guessed_labels)) / len(true_labels)
 
 
def wilson_interval(k, n, conf=0.95):
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half
 
 
def log_odds(document, model, pos="pos", neg="neg"):
    return score_doc_label(document, pos, model) - score_doc_label(document, neg, model)
 
 
def sanity_checks(model):
    print("\n[Part 1] Sanity checks (alpha = %g)" % model["alpha"])
    print(f"  {'document':<34} | {'P(doc, pos)':<12} | {'P(doc, neg)':<12} | guess")
    print("  " + "-" * 72)
    rows = []
    for doc in (["great"], ["bad"], ["excellent"], ["waste"], ["boring"], ["recommend"],
                ["a", "top-quality", "performance"], ["not", "good"], ["not", "bad"]):
        sp, sn = score_doc_label(doc, "pos", model), score_doc_label(doc, "neg", model)
        rows.append((doc, np.exp(sp), np.exp(sn), classify_nb(doc, model)))
        print(f"  {str(doc):<34} | {np.exp(sp):<12.3e} | {np.exp(sn):<12.3e} | {rows[-1][3]}")
    great = rows[0]
    assert great[1] > great[2] and rows[1][2] > rows[1][1], "great/bad sanity check failed"
    print(f"  'top-quality' seen in training: {'top-quality' in model['log_lik']['pos']}")
    return rows
 
 
def choose_alpha(train_docs, train_labels, alphas, folds=5):
    n = len(train_docs)
    edges = np.linspace(0, n, folds + 1).astype(int)
    accs = np.zeros((folds, len(alphas)))
    for f in range(folds):
        a, b = edges[f], edges[f + 1]
        td, tl = train_docs[:a] + train_docs[b:], train_labels[:a] + train_labels[b:]
        vd, vl = train_docs[a:b], train_labels[a:b]
        for j, alpha in enumerate(alphas):
            accs[f, j] = accuracy(vl, classify_documents(vd, train_nb(td, tl, alpha)))
    mean = accs.mean(axis=0)
    return alphas[int(np.argmax(mean))], mean, accs.std(axis=0, ddof=1) / np.sqrt(folds)
 
 
def evaluate(train_docs, train_labels, eval_docs, eval_labels):
    print("\n[Part 2] Evaluation")
    alphas = [0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    best, val_accs, val_se = choose_alpha(train_docs, train_labels, alphas)
    print("  5-fold cross-validated accuracy on the training data:")
    for a, v, e in zip(alphas, val_accs, val_se):
        print(f"    alpha = {a:<5g}: {v:.4f} (+/- {e:.4f} s.e.)" + ("   <- chosen" if a == best else ""))
 
    model = train_nb(train_docs, train_labels, alpha=best)
    guesses = classify_documents(eval_docs, model)
    acc = accuracy(eval_labels, guesses)
    n, k = len(eval_labels), sum(t == g for t, g in zip(eval_labels, guesses))
    lo, hi = wilson_interval(k, n)
    majority = Counter(train_labels).most_common(1)[0][0]
    base = accuracy(eval_labels, [majority] * n)
    p = stats.binomtest(k, n, base, alternative="greater").pvalue
    acc1 = accuracy(eval_labels, classify_documents(eval_docs, train_nb(train_docs, train_labels, 1.0)))
 
    print(f"\n  training docs = {len(train_docs)}, evaluation docs = {n}, vocabulary = {model['vocab_size']}")
    print(f"  TEST ACCURACY (alpha = {best:g}) = {acc:.4f}  ({k}/{n})")
    print(f"  95% Wilson CI = [{lo:.4f}, {hi:.4f}]")
    print(f"  (alpha = 1, plain add-one smoothing: {acc1:.4f})")
    print(f"  majority-class baseline ('{majority}') = {base:.4f}; binomial test p = {p:.2e}")
 
    cm = {(t, g): 0 for t in model["classes"] for g in model["classes"]}
    for t, g in zip(eval_labels, guesses):
        cm[(t, g)] += 1
    print("\n  confusion matrix (rows = true, columns = guessed):")
    print("          " + "  ".join(f"{g:>6}" for g in model["classes"]))
    for t in model["classes"]:
        print(f"    {t:<5} " + "  ".join(f"{cm[(t, g)]:>6}" for g in model["classes"]))
    for c in model["classes"]:
        tp = cm[(c, c)]
        prec = tp / max(1, sum(cm[(t, c)] for t in model["classes"]))
        rec = tp / max(1, sum(cm[(c, g)] for g in model["classes"]))
        print(f"    {c}: precision = {prec:.4f}, recall = {rec:.4f}")
 
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(alphas, np.array(val_accs) * 100, yerr=np.array(val_se) * 100, fmt="o-", color="steelblue",
                linewidth=2, capsize=3, label="5-fold CV accuracy (+/- 1 s.e.)")
    ax.set_xscale("log")
    ax.axvline(best, color="red", linestyle="--", linewidth=1, label=f"chosen alpha = {best:g}")
    ax.set_xlabel("Smoothing parameter alpha (log scale)")
    ax.set_ylabel("Cross-validated accuracy (%)")
    ax.set_title("Part 2: Choosing the smoothing strength (training data only)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a4_part2_alpha.png"), dpi=120)
    plt.close(fig)
    return model, guesses, {"acc": acc, "ci": (lo, hi), "k": k, "n": n, "base": base, "p": p,
                            "alpha": best, "acc_alpha1": acc1, "cm": cm}
 
 
# part 3: error analysis
 
def word_contributions(document, model, pos="pos", neg="neg"):
    out = []
    for w in document:
        lp = model["log_lik"][pos].get(w, model["log_unseen"][pos])
        ln = model["log_lik"][neg].get(w, model["log_unseen"][neg])
        out.append((w, lp - ln))
    return out
 
 
def error_analysis(eval_docs, eval_labels, guesses, model, max_len=40, n_show=6):
    print("\n[Part 3] Error analysis")
    lo = np.array([log_odds(d, model) for d in eval_docs])
    wrong = [i for i, (t, g) in enumerate(zip(eval_labels, guesses)) if t != g]
    right = [i for i in range(len(eval_docs)) if i not in set(wrong)]
    lens = np.array([len(d) for d in eval_docs])
    print(f"  misclassified: {len(wrong)}  (true pos -> neg: {sum(eval_labels[i] == 'pos' for i in wrong)}, "
          f"true neg -> pos: {sum(eval_labels[i] == 'neg' for i in wrong)})")
    print(f"  median length: wrong {np.median(lens[wrong]):.0f} tokens, right {np.median(lens[right]):.0f} tokens")
    print(f"  median |log-odds|: wrong {np.median(np.abs(lo[wrong])):.2f}, right {np.median(np.abs(lo[right])):.2f}")
    neg_words = {"not", "n't", "no", "never", "nothing", "but"}
    has = lambda i: any(w in neg_words for w in eval_docs[i])
    print(f"  docs containing not/n't/no/never/nothing/but: wrong {np.mean([has(i) for i in wrong])*100:.1f}%, "
          f"right {np.mean([has(i) for i in right])*100:.1f}%")
 
    # short docs where the model was most confidently wrong
    short_wrong = sorted([i for i in wrong if lens[i] <= max_len], key=lambda i: (-abs(lo[i]), i))[:n_show]
    examples = []
    for i in short_wrong:
        contrib = word_contributions(eval_docs[i], model)
        towards_guess = sorted(set(contrib), key=lambda t: (-t[1] if guesses[i] == "pos" else t[1], t[0]))[:5]
        examples.append((i, eval_labels[i], guesses[i], lo[i], " ".join(eval_docs[i]), towards_guess))
        print(f"\n  eval doc #{i}: true = {eval_labels[i]}, guessed = {guesses[i]}, "
              f"log-odds (pos - neg) = {lo[i]:+.2f}, P(guess | doc) = {1 / (1 + np.exp(-abs(lo[i]))):.4f}")
        print(f"    text: {' '.join(eval_docs[i])}")
        print("    words pushing towards the wrong label: " +
              ", ".join(f"{w} ({v:+.2f})" for w, v in towards_guess))
 
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(-60, 60, 61)
    ax.hist(np.clip(lo[right], -60, 60), bins=bins, alpha=0.6, color="tab:green", label=f"Correct ({len(right)})")
    ax.hist(np.clip(lo[wrong], -60, 60), bins=bins, alpha=0.8, color="tab:red", label=f"Misclassified ({len(wrong)})")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("log P(pos | doc) - log P(neg | doc)   (clipped at +/-60)")
    ax.set_ylabel("Number of evaluation documents")
    ax.set_title("Part 3: How confident the classifier is, for right and wrong guesses")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a4_part3_confidence.png"), dpi=120)
    plt.close(fig)
    return examples
 
 
if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 4: Text Classification with Naive Bayes")
    print("=" * 70)
    docs, labels = read_documents(DATA)
    train_docs, train_labels, eval_docs, eval_labels = split_data(docs, labels)
    print(f"  {len(docs)} reviews: {dict(Counter(labels))}")
    sanity_checks(train_nb(train_docs, train_labels, alpha=1.0))
    model, guesses, res = evaluate(train_docs, train_labels, eval_docs, eval_labels)
    error_analysis(eval_docs, eval_labels, guesses, model)
    print("\nAssignment 4 complete.")
 
