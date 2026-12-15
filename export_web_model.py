"""Export the trained ensemble and TF-IDF vocabulary to web/model.json for the browser detector."""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from feature_extraction import FeatureExtractor
from model import PhishingDetector
df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'emails.csv'))
texts = (df['subject'].fillna('') + ' ' + df['body'].fillna('')).tolist()
y = df['label'].values
ext = FeatureExtractor(max_tfidf_features=100)
X = ext.fit_transform(texts).tocsr()
det = PhishingDetector()
det.split_data(X, y)
det.train()
_, _, acc = det.evaluate()
print('acc', acc)
m = det.model
def tree(t):
    t = t.tree_
    return {"l": t.children_left.tolist(), "r": t.children_right.tolist(),
            "f": t.feature.tolist(), "t": [round(float(v), 6) for v in t.threshold],
            "v": [round(float(v), 6) for v in t.value[:, 0, :].reshape(len(t.value), -1)[:, -1]]}
rf = m.named_estimators_['rf']
rf_trees = []
for est in rf.estimators_:
    tt = est.tree_
    vals = tt.value[:, 0, :]
    vals = vals / vals.sum(axis=1, keepdims=True)
    rf_trees.append({"l": tt.children_left.tolist(), "r": tt.children_right.tolist(),
        "f": tt.feature.tolist(), "t": [round(float(v), 6) for v in tt.threshold],
        "v": [round(float(v), 5) for v in vals[:, 1]]})
gb = m.named_estimators_['gb']
gb_trees = []
for est in gb.estimators_[:, 0]:
    tt = est.tree_
    gb_trees.append({"l": tt.children_left.tolist(), "r": tt.children_right.tolist(),
        "f": tt.feature.tolist(), "t": [round(float(v), 6) for v in tt.threshold],
        "v": [round(float(v), 6) for v in tt.value[:, 0, 0]]})
init = gb._raw_predict_init(X[:1])[0, 0]
lr = m.named_estimators_['lr']
tf = ext.tfidf
out = {
  "accuracy": float(acc),
  "features": ext.feature_names_,
  "tfidf": {"vocab": {k: int(v) for k, v in tf.vocabulary_.items()}, "idf": [float(v) for v in tf.idf_],
            "stop": sorted(tf.get_stop_words())},
  "rf": rf_trees,
  "gb": {"init": float(init), "lr": gb.learning_rate, "trees": gb_trees},
  "lr": {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
}
import os
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web'), exist_ok=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'model.json'), 'w'), separators=(',', ':'))
# reference predictions for verification
samples = ["URGENT: Your account has been compromised act now! Click http://192.168.1.45/verify FAILURE TO ACT!",
           "Team standup notes. Hi team, here are the notes from today's standup meeting. Have a great weekend! - Sarah"] + texts[:20]
Xs = ext.transform(samples)
json.dump({"texts": samples, "proba": m.predict_proba(Xs)[:, 1].tolist()}, open('/tmp/maildetect_ref.json', 'w'))
