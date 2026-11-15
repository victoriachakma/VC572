import os
import sys
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
 
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# the Naive Bayes model itself comes from a4.py, so these results use exactly the same code
from a4 import (DATA, MEDIA, split_data, read_documents, train_nb, classify_documents,
                accuracy, wilson_interval)
 
ALPHA = 3.0     # smoothing chosen by cross-validation in a4.py (Part 2)
 
 
# helper functions
 
def read_documents_with_topics(doc_file):
    docs, labels, topics = [], [], []
    with open(doc_file, encoding="utf-8") as f:
        for line in f:
            words = line.strip().split()
            if len(words) < 3:
                continue
            topics.append(words[0])
            labels.append(words[1])
            docs.append(words[3:])
    return docs, labels, topics
 
 
def mcnemar_test(true, guess_a, guess_b):
    a_only = sum(t == a and t != b for t, a, b in zip(true, guess_a, guess_b))
    b_only = sum(t == b and t != a for t, a, b in zip(true, guess_a, guess_b))
    n = a_only + b_only
    p = stats.binomtest(min(a_only, b_only), n, 0.5).pvalue if n else 1.0
    return a_only, b_only, p
 
 
# part 4 (optional): learning curve
 
def learning_curve(train_docs, train_labels, eval_docs, eval_labels,
                   fractions=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
                   repeats=5, seed=0):
    print("\n[Optional] Learning curve (alpha = %g, %d random subsets per size)" % (ALPHA, repeats))
    rng = np.random.RandomState(seed)
    n = len(train_docs)
    rows = []
    print(f"  {'fraction':<9} | {'# docs':<7} | {'test acc (mean)':<16} | {'std':<7} | {'train acc':<9}")
    print("  " + "-" * 60)
    for frac in fractions:
        k = max(2, int(round(frac * n)))
        reps = 1 if k == n else repeats
        test_accs, train_accs = [], []
        for _ in range(reps):
            idx = rng.choice(n, size=k, replace=False) if k < n else np.arange(n)
            d = [train_docs[i] for i in idx]
            l = [train_labels[i] for i in idx]
            model = train_nb(d, l, ALPHA)
            test_accs.append(accuracy(eval_labels, classify_documents(eval_docs, model)))
            train_accs.append(accuracy(l, classify_documents(d, model)))
        rows.append((frac, k, np.mean(test_accs), np.std(test_accs, ddof=1) if reps > 1 else 0.0,
                     np.mean(train_accs)))
        print(f"  {frac:<9.0%} | {k:<7} | {rows[-1][2]:<16.4f} | {rows[-1][3]:<7.4f} | {rows[-1][4]:.4f}")
 
    full = rows[-1]
    lo, hi = wilson_interval(round(full[2] * len(eval_labels)), len(eval_labels))
    half = next(r for r in rows if r[0] == 0.5)
    print(f"  full training set: {full[2]:.4f}, 95% CI [{lo:.4f}, {hi:.4f}]; 50% of the data: {half[2]:.4f}")
 
    ks = np.array([r[1] for r in rows])
    te = np.array([r[2] for r in rows]) * 100
    sd = np.array([r[3] for r in rows]) * 100
    tr = np.array([r[4] for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(ks, tr, "s--", color="gray", linewidth=1.5, markersize=5, label="Training accuracy")
    ax.errorbar(ks, te, yerr=sd, fmt="o-", color="steelblue", linewidth=2, capsize=3,
                label=f"Test accuracy (mean +/- 1 std over {repeats} subsets)")
    ax.fill_between([ks[0], ks[-1]], lo * 100, hi * 100, color="steelblue", alpha=0.08,
                    label="95% CI of full-data test accuracy")
    ax.set_xscale("log")
    ax.set_xlabel("Number of training documents (log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Optional: Learning curve (evaluation set fixed at 2,383 reviews)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a4_opt_learning_curve.png"), dpi=120)
    plt.close(fig)
    return rows, (lo, hi)
 
 
# part 5 (optional): most informative features
 
def word_log_ratios(model, pos="pos", neg="neg"):
    lp, ln = model["log_lik"][pos], model["log_lik"][neg]
    return {w: lp[w] - ln[w] for w in lp}
 
 
def print_top_nb(k, model, pos="pos", neg="neg"):
    r = word_log_ratios(model, pos, neg)
    ranked = sorted(r, key=lambda w: (r[w], w))          # ties broken alphabetically, so the lists are reproducible
    top_pos = sorted(r, key=lambda w: (-r[w], w))[:k]
    top_neg = ranked[:k]
    print(f"  alpha = {model['alpha']:g}")
    print(f"    {pos}: " + ", ".join(f"{w} ({r[w]:+.2f})" for w in top_pos))
    print(f"    {neg}: " + ", ".join(f"{w} ({r[w]:+.2f})" for w in top_neg))
    return top_pos, top_neg
 
 
def informative_features(train_docs, train_labels, k=15, vis_alpha=100.0):
    print("\n[Optional] Most informative words")
    tops = {}
    for a in (1.0, 3.0, 100.0, 1000.0):
        tops[a] = print_top_nb(k, train_nb(train_docs, train_labels, a))
 
    # how often do the alpha = 1 top words actually occur?
    m1 = train_nb(train_docs, train_labels, 1.0)
    total = lambda w: m1["word_counts"]["pos"][w] + m1["word_counts"]["neg"][w]
    print("  training-set counts of the alpha = 1 top words: " +
          ", ".join(f"{w} {total(w)}" for w in tops[1.0][0][:5] + tops[1.0][1][:5]))
 
    # scatterplot: log-ratio vs frequency, at the smoothing that gives readable lists
    model = train_nb(train_docs, train_labels, vis_alpha)
    r = word_log_ratios(model)
    words = [w for w in r if total(w) >= 20]          # leave out very rare words for readability
    x = np.array([r[w] for w in words])
    f = np.array([total(w) for w in words])
    top_pos, top_neg = tops[vis_alpha]
    fig, ax = plt.subplots(figsize=(11, 7))
    colors = np.where(x > 0, "tab:green", "tab:red")
    ax.scatter(x, f, s=np.clip(np.sqrt(f), 3, 120), c=colors, alpha=0.25, edgecolors="none")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yscale("log")
    labelled = top_pos + top_neg
    ax.scatter([r[w] for w in labelled], [total(w) for w in labelled], s=18,
               c=["darkgreen" if r[w] > 0 else "darkred" for w in labelled], zorder=3)
    texts = [ax.text(r[w], total(w), w, fontsize=9, fontweight="bold",
                     color="darkgreen" if r[w] > 0 else "darkred") for w in labelled]
    try:                                    # spread overlapping labels out, if adjustText is installed
        from adjustText import adjust_text # type: ignore
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except ImportError:
        pass
    ax.set_xlabel(f"log P(word | pos) - log P(word | neg)   (alpha = {vis_alpha:g})")
    ax.set_ylabel("Occurrences in the training set (log scale)")
    ax.set_title(f"Optional: Word polarity vs. frequency (words seen at least 20 times; "
                 f"top {k} per class labelled)")
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a4_opt_informative_words.png"), dpi=120)
    plt.close(fig)
    return tops
 
 
# part 6 (optional): domain sensitivity
 
def domain_sensitivity(docs, labels, topics, focus=("camera", "books"), frac=0.80):
    print("\n[Optional] Domain sensitivity (alpha = %g)" % ALPHA)
    names = sorted(set(topics))
    split = {}
    for t in names:
        idx = [i for i, tt in enumerate(topics) if tt == t]
        d = [docs[i] for i in idx]
        l = [labels[i] for i in idx]
        split[t] = split_data(d, l, frac)
    models = {t: train_nb(split[t][0], split[t][1], ALPHA) for t in names}
    guesses = {(a, b): classify_documents(split[b][2], models[a]) for a in names for b in names}
    acc = {(a, b): accuracy(split[b][3], guesses[(a, b)]) for a in names for b in names}
 
    print("  accuracy, rows = trained on, columns = tested on:")
    print("            " + "".join(f"{b:>10}" for b in names))
    for a in names:
        print(f"  {a:<9} " + "".join(f"{acc[(a, b)]:>10.4f}" for b in names))
    print("  sizes (train / test): " + ", ".join(f"{t} {len(split[t][0])}/{len(split[t][2])}" for t in names))
 
    # the focused comparison: same test set, in-domain vs cross-domain classifier
    src, tgt = focus
    results = []
    for train_t, test_t in ((src, src), (tgt, src), (tgt, tgt), (src, tgt)):
        n = len(split[test_t][3])
        k = round(acc[(train_t, test_t)] * n)
        results.append((train_t, test_t, acc[(train_t, test_t)], wilson_interval(k, n), n))
    print(f"\n  {'trained on':<11} | {'tested on':<10} | {'accuracy':<9} | 95% CI")
    print("  " + "-" * 56)
    for train_t, test_t, a, (lo, hi), n in results:
        print(f"  {train_t:<11} | {test_t:<10} | {a:<9.4f} | [{lo:.4f}, {hi:.4f}]")
    tests = {}
    for test_t, other in ((src, tgt), (tgt, src)):
        true = split[test_t][3]
        a_only, b_only, p = mcnemar_test(true, guesses[(test_t, test_t)], guesses[(other, test_t)])
        drop = acc[(test_t, test_t)] - acc[(other, test_t)]
        tests[test_t] = (drop, a_only, b_only, p)
        print(f"  {test_t} test set: in-domain {acc[(test_t, test_t)]:.4f} vs from {other} {acc[(other, test_t)]:.4f} "
              f"-> drop {drop*100:.1f} points; right only in-domain {a_only}, right only cross-domain {b_only}, "
              f"McNemar p = {p:.2e}")
 
    in_dom = np.mean([acc[(t, t)] for t in names])
    cross = np.mean([acc[(a, b)] for a in names for b in names if a != b])
    print(f"\n  mean in-domain accuracy {in_dom:.4f}, mean cross-domain {cross:.4f} (drop {100*(in_dom-cross):.1f} points)")
    for b in names:
        best_other = max((a for a in names if a != b), key=lambda a: acc[(a, b)])
        worst_other = min((a for a in names if a != b), key=lambda a: acc[(a, b)])
        print(f"    tested on {b:<9}: best other source {best_other} ({acc[(best_other, b)]:.4f}), "
              f"worst {worst_other} ({acc[(worst_other, b)]:.4f})")
 
    # words that flip meaning between the two focus domains
    r_src = word_log_ratios(train_nb(split[src][0], split[src][1], 100.0))
    r_tgt = word_log_ratios(train_nb(split[tgt][0], split[tgt][1], 100.0))
    cnt_src = Counter(w for d in split[src][0] for w in d)
    cnt_tgt = Counter(w for d in split[tgt][0] for w in d)
    shared = [w for w in r_src if w in r_tgt and cnt_src[w] >= 10 and cnt_tgt[w] >= 10]
    flips = sorted(shared, key=lambda w: (-abs(r_src[w] - r_tgt[w]), w))[:12]
    print(f"  words whose polarity differs most between {src} and {tgt} (alpha = 100, >=10 uses in each):")
    for w in flips:
        print(f"    {w:<14} {src}: {r_src[w]:+.3f}   {tgt}: {r_tgt[w]:+.3f}")
    only = lambda a, b: sorted((w for w in r_src if cnt_src[w] >= 20 and cnt_tgt[w] == 0) if a == src else
                               (w for w in r_tgt if cnt_tgt[w] >= 20 and cnt_src[w] == 0),
                               key=lambda w: (-(cnt_src[w] if a == src else cnt_tgt[w]), w))[:10]
    print(f"  common {src} words never seen in {tgt} training: {only(src, tgt)}")
    print(f"  common {tgt} words never seen in {src} training: {only(tgt, src)}")
 
    M = np.array([[acc[(a, b)] for b in names] for a in names]) * 100
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(M, cmap="viridis", vmin=np.floor(M.min() / 5) * 5, vmax=np.ceil(M.max() / 5) * 5)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=10,
                    color="black" if M[i, j] > M.mean() else "white",
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Tested on")
    ax.set_ylabel("Trained on")
    ax.set_title("Optional: Accuracy (%) when training on one topic and testing on another\n"
                 "(diagonal = same topic)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a4_opt_domain_matrix.png"), dpi=120)
    plt.close(fig)
    return acc, results, tests
 
 
if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 4: Optional Tasks")
    print("=" * 70)
    docs, labels = read_documents(DATA)
    train_docs, train_labels, eval_docs, eval_labels = split_data(docs, labels)
    learning_curve(train_docs, train_labels, eval_docs, eval_labels)
    informative_features(train_docs, train_labels)
    domain_sensitivity(*read_documents_with_topics(DATA))
    print("\nOptional tasks complete.")
 
