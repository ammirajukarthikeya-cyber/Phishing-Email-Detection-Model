// Browser port of feature_extraction.py + the soft-voting ensemble from model.py.
// The model weights in model.json are exported from the trained scikit-learn pipeline.

const PHISHING_KEYWORDS = [
  "urgent", "immediately", "verify", "suspend", "account", "password",
  "click", "confirm", "update", "expire", "unauthorized", "security",
  "alert", "warning", "locked", "compromised", "unusual", "activity",
  "billing", "payment", "invoice", "refund", "prize", "winner",
  "congratulations", "gift", "offer", "limited", "act now", "free",
  "login", "credentials", "ssn", "social security", "bank",
  "final notice", "failure", "restricted", "disabled",
];
const URGENCY_PHRASES = [
  "act now", "immediate action", "within 24 hours", "within 48 hours",
  "don't delay", "time is running out", "final warning", "last chance",
  "before it's too late", "hurry", "expires soon", "limited time",
  "right away", "as soon as possible", "without delay",
];
const URL_SHORTENERS = ["bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly"];
const SUSPICIOUS_TLDS = [".xyz", ".tk", ".ru", ".cn", ".top", ".info", ".co"];

export function extractUrls(text) {
  return text.match(/https?:\/\/[^\s<>"']+/gi) || [];
}

export function suspiciousUrls(urls) {
  return urls.filter((url) => {
    const u = url.toLowerCase();
    if (/\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}/.test(url)) return true;
    if (URL_SHORTENERS.some((s) => u.includes(s))) return true;
    const domain = url.split("//").pop().split("/")[0];
    if ((domain.match(/\./g) || []).length >= 4) return true;
    if (SUSPICIOUS_TLDS.some((t) => u.endsWith(t) || u.includes(t + "/"))) return true;
    return url.length > 75;
  });
}

const matched = (text, list) => {
  const lower = text.toLowerCase();
  return list.filter((k) => lower.includes(k));
};

export function handcrafted(text) {
  const urls = extractUrls(text);
  const letters = text.match(/\p{L}/gu) || [];
  const upper = letters.filter((c) => /\p{Lu}/u.test(c)).length;
  const lower = text.toLowerCase();
  return {
    url_count: urls.length,
    suspicious_url_count: suspiciousUrls(urls).length,
    has_https: urls.some((u) => u.includes("https://")) ? 1 : 0,
    phishing_keyword_count: matched(text, PHISHING_KEYWORDS).length,
    urgency_score: matched(text, URGENCY_PHRASES).length,
    capital_ratio: letters.length ? upper / letters.length : 0,
    special_char_count: (text.match(/[^\p{L}\p{N}\s]/gu) || []).length,
    exclamation_count: (text.match(/!/g) || []).length,
    body_length: [...text].length,
    has_html_tags: /<[^>]+>/.test(text) ? 1 : 0,
    has_attachment_mention: ["attached", "attachment", "enclosed", "see attached"].some((w) => lower.includes(w)) ? 1 : 0,
  };
}

function tfidf(text, model) {
  const { vocab, idf, stop } = model.tfidf;
  const stopSet = model._stop || (model._stop = new Set(stop));
  const tokens = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []).filter((t) => !stopSet.has(t));
  const counts = new Map();
  const add = (term) => {
    if (term in vocab) counts.set(vocab[term], (counts.get(vocab[term]) || 0) + 1);
  };
  tokens.forEach((t, i) => {
    add(t);
    if (i + 1 < tokens.length) add(t + " " + tokens[i + 1]);
  });
  const vec = new Array(idf.length).fill(0);
  let norm = 0;
  for (const [idx, c] of counts) {
    vec[idx] = c * idf[idx];
    norm += vec[idx] * vec[idx];
  }
  norm = Math.sqrt(norm);
  return norm ? vec.map((v) => v / norm) : vec;
}

function leaf(tree, x) {
  let n = 0;
  while (tree.l[n] !== -1) n = Math.fround(x[tree.f[n]]) <= tree.t[n] ? tree.l[n] : tree.r[n];
  return tree.v[n];
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

export function predict(subject, body, model) {
  const text = `${subject} ${body}`;
  const hand = handcrafted(text);
  const x = [...Object.values(hand), ...tfidf(text, model)];

  const rf = model.rf.reduce((s, t) => s + leaf(t, x), 0) / model.rf.length;
  const gb = sigmoid(model.gb.init + model.gb.lr * model.gb.trees.reduce((s, t) => s + leaf(t, x), 0));
  const lr = sigmoid(model.lr.coef.reduce((s, w, i) => s + w * x[i], model.lr.intercept));
  const probability = (rf + gb + lr) / 3;

  const urls = extractUrls(text);
  return {
    probability,
    isPhishing: probability >= 0.5,
    models: { rf, gb, lr },
    features: hand,
    signals: {
      keywords: matched(text, PHISHING_KEYWORDS),
      urgency: matched(text, URGENCY_PHRASES),
      urls,
      suspiciousUrls: suspiciousUrls(urls),
    },
  };
}
