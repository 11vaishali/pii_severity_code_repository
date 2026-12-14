"""
Record-level PII severity classification on PII43k.

Usage:  python run.py PII43k.csv
Outputs are written to the results/ folder.

Models: majority class, local regex baseline, URA-only decision tree,
logistic regression (TF-IDF), Random Forest (TF-IDF) and hybrid Random Forest
(TF-IDF + URA). Evaluation: stratified 80/20 hold-out, stratified five-fold
cross-validation on the working set, and five-fold stratified group
cross-validation with MinHash template clusters as groups.
"""
import ast
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
LABELS = ["None", "Low", "Medium", "High"]
SEED = 42

# ---------------------------------------------------------------- mapping
TIERS = {
    3: "FULLNAME NAME FIRSTNAME LASTNAME ACCOUNTNUMBER ACCOUNTNAME CREDITCARDNUMBER "
       "CREDITCARDCVV IBAN BIC USERNAME PASSWORD PIN MASKEDNUMBER DISPLAYNAME "
       "BITCOINADDRESS ETHEREUMADDRESS LITECOINADDRESS",
    2: "EMAIL IP IPV4 IPV6 MAC USERAGENT",
    1: "CITY STATE COUNTY STREETADDRESS STREET BUILDINGNUMBER SECONDARYADDRESS ZIPCODE "
       "NEARBYGPSCOORDINATE ORDINALDIRECTION JOBAREA JOBTITLE JOBTYPE JOBDESCRIPTOR URL "
       "NUMBER AMOUNT CURRENCY CURRENCYNAME CURRENCYCODE CURRENCYSYMBOL CREDITCARDISSUER "
       "GENDER SEX SEXTYPE",
}
MAPPING = {c: t for t, s in TIERS.items() for c in s.split()}
json.dump({c: LABELS[t] for c, t in MAPPING.items()}, open(OUT / "mapping.json", "w"), indent=2)

# ---------------------------------------------------------------- load + validate
rows, bad = [], []
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f)
    next(reader)
    for i, a in enumerate(reader):
        try:
            assert len(a) == 4 and all("\x00" not in s for s in a) and a[1].strip()
            tags = ast.literal_eval(a[3])
            assert len(tags) == len(ast.literal_eval(a[2]))
            cats = {t[2:] for t in tags if t.startswith(("B-", "I-"))}
            assert cats <= MAPPING.keys()
            tier = max([MAPPING[c] for c in cats], default=0)   # highest tier wins
            rows.append((i, a[0], a[1], sorted(cats), tier))
        except Exception as e:
            bad.append([i, type(e).__name__])

d = pd.DataFrame(rows, columns=["id", "template", "text", "cats", "y"])
d["norm"] = d.text.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
before = len(d)
d = d.drop_duplicates("norm").reset_index(drop=True)
x, y = d.text.to_numpy(), d.y.to_numpy()

# per-record type-token ratio (URA)
tok = [re.findall(r"\b\w+\b", s.lower()) for s in x]
u = np.array([len(set(t)) / len(t) if t else 0.0 for t in tok])

# ---------------------------------------------------------------- template clusters
def template_words(t):
    t = re.sub(r"\[[^\]]+\]", " pii ", t.lower())
    t = re.sub(r"^\s*\d+[.)]\s*", "", t)
    return re.sub(r"[^\w]+", " ", t).split()

exact_group = np.array([" ".join(template_words(t)) for t in d.template])

lsh = MinHashLSH(threshold=0.7, num_perm=128)
hashes = []
for k, words in enumerate(template_words(t) for t in d.template):
    shingles = {" ".join(words[j:j + 3]) for j in range(max(1, len(words) - 2))}
    m = MinHash(num_perm=128, seed=SEED)
    for s in shingles:
        m.update(s.encode())
    hashes.append(m)
    lsh.insert(k, m)
parent = list(range(len(d)))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a
for k, m in enumerate(hashes):
    for j in lsh.query(m):
        ra, rb = find(k), find(j)
        if ra != rb:
            parent[ra] = rb
cluster = np.array([find(k) for k in range(len(d))])
csize = pd.Series(cluster).value_counts()

idx = np.arange(len(d))
tr, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
audit = dict(
    valid=before, excluded=bad, duplicates=before - len(d), n=len(d),
    counts=np.bincount(y, minlength=4).tolist(),
    holdout=np.bincount(y[te], minlength=4).tolist(),
    exact_template_groups=int(len(set(exact_group))),
    exact_template_overlap_holdout=int(np.isin(exact_group[te], exact_group[tr]).sum()),
    minhash=dict(shingle=3, num_perm=128, threshold=0.7,
                 clusters=int(len(csize)), largest=int(csize.max()),
                 singletons=int((csize == 1).sum()),
                 holdout_records_sharing_cluster_with_working=int(np.isin(cluster[te], cluster[tr]).sum())),
    ura_range=[float(u.min()), float(u.max())],
    ura_median=float(np.median(u)), tokens_median=float(np.median([len(t) for t in tok])),
)
json.dump(audit, open(OUT / "audit.json", "w"), indent=2)
print({k: v for k, v in audit.items() if k != "excluded"}, flush=True)

# ---------------------------------------------------------------- local regex baseline
PATTERNS = {
    3: [r"\b(?:\d[ -]?){13,19}\b", r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b", r"\b\d{3}-\d{2}-\d{4}\b"],
    2: [r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"],
    1: [r"https?://\S+"],
}
RULES = {k: [re.compile(p, re.I) for p in ps] for k, ps in PATTERNS.items()}
regex = np.array([max([k for k, ps in RULES.items() if any(p.search(s) for p in ps)], default=0) for s in x])

# ---------------------------------------------------------------- evaluation helpers
metrics, reports, preds, matrices, cats_out = [], [], [], {}, []
DETAIL = {"holdout"}

def save(name, split, b, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y[b], p, labels=range(4), average="macro", zero_division=0)
    metrics.append(dict(model=name, split=split, accuracy=accuracy_score(y[b], p), precision=pr, recall=rc, f1=f1))
    if split in DETAIL:
        matrices[f"{name}_{split}"] = confusion_matrix(y[b], p, labels=range(4)).tolist()
        rep = classification_report(y[b], p, labels=range(4), target_names=LABELS, output_dict=True, zero_division=0)
        reports.extend(dict(model=name, split=split, tier=k, **rep[k]) for k in LABELS)
        preds.extend(dict(id=int(d.id.iloc[j]), split=split, model=name, true=LABELS[y[j]], pred=LABELS[v]) for j, v in zip(b, p))
        for c in MAPPING:
            mask = np.array([c in z for z in d.cats.iloc[b]])
            cats_out.append(dict(model=name, split=split, category=c, support=int(mask.sum()),
                                 record_tier_accuracy=float(np.mean(p[mask] == y[b][mask])) if mask.any() else None,
                                 binary_flag_rate=float(np.mean(p[mask] > 0)) if mask.any() else None))

def make_rf():
    return RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1,
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)

def run(a, b, split):
    vec = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A, B = vec.fit_transform(x[a]), vec.transform(x[b])
    AU = hstack([A, csr_matrix(u[a, None])], format="csr")
    BU = hstack([B, csr_matrix(u[b, None])], format="csr")

    save("majority", split, b, np.repeat(np.bincount(y[a]).argmax(), len(b)))
    save("regex_local", split, b, regex[b])
    lr = LogisticRegression(C=1, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=SEED).fit(A, y[a])
    save("LR", split, b, lr.predict(B))
    tree = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED).fit(u[a, None], y[a])
    save("URA_tree", split, b, tree.predict(u[b, None]))

    for name, aa, bb in [("RF_TFIDF", A, B), ("RF_hybrid", AU, BU)]:
        rf = make_rf().fit(aa, y[a])
        p = rf.predict(bb)
        save(name, split, b, p)
        if name == "RF_hybrid" and split == "holdout":
            conf = rf.predict_proba(bb).max(axis=1)
            score = 0.6 * conf + 0.3 * u[b] + 0.1 * (regex[b] > 0)
            band = np.digitize(score, [0.2, 0.5, 0.8])
            save("score_regex_proxy", split, b, band)
            pd.DataFrame(dict(id=d.id.iloc[b].to_numpy(), true=y[b], rf=p, confidence=conf, ura=u[b],
                              regex_flag=regex[b] > 0, score=score, score_tier=band)).to_csv(OUT / "scores.csv", index=False)
            names = list(vec.get_feature_names_out()) + ["URA"]
            order = np.argsort(rf.feature_importances_)[::-1]
            pd.DataFrame(dict(feature=np.array(names)[order], importance=rf.feature_importances_[order])).to_csv(OUT / "rf_importance.csv", index=False)
            pd.DataFrame(lr.coef_.T, index=vec.get_feature_names_out(), columns=LABELS).to_csv(OUT / "lr_coefficients.csv")
            json.dump(dict(score_min=float(score.min()), score_max=float(score.max()),
                           band_counts=np.bincount(band, minlength=4).tolist(),
                           agreement_with_rf=float(np.mean(p == band)), kappa_with_rf=float(cohen_kappa_score(p, band)),
                           kappa_with_truth=float(cohen_kappa_score(y[b], band))),
                      open(OUT / "score_audit.json", "w"), indent=2)
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    print("finished", split, flush=True)

run(tr, te, "holdout")
for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr])):
    run(tr[a], tr[b], f"cv{i + 1}")
for i, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr], cluster[tr])):
    assert not set(cluster[tr[a]]) & set(cluster[tr[b]])
    run(tr[a], tr[b], f"gcv{i + 1}")

pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
pd.DataFrame(reports).to_csv(OUT / "per_class.csv", index=False)
json.dump(matrices, open(OUT / "matrices.json", "w"), indent=2)
pd.DataFrame(preds).to_csv(OUT / "predictions.csv", index=False)
pd.DataFrame(cats_out).to_csv(OUT / "category_subgroups.csv", index=False)
print("done", flush=True)
