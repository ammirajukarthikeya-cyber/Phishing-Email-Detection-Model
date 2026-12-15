import { predict } from "./detector.js";

const SAMPLES = [
  ["URGENT: Your account has been compromised - act now!",
   "Dear Customer, We have detected unauthorized access to your account. Your account will be suspended within 24 hours unless you verify your identity immediately. Click here to secure your account: http://192.168.1.45/verify-account?user=target123 FAILURE TO ACT WILL RESULT IN PERMANENT ACCOUNT DELETION!"],
  ["Team standup notes - Sprint 22",
   "Hi team, Here are the notes from today's standup meeting. Frontend: Completed the dashboard redesign, merged PR #487. Backend: API performance optimization deployed to staging. QA: All regression tests passing. Next planning session is Monday at 10 AM. Have a great weekend! - Sarah"],
  ["Congratulations! You've won a $5000 prize!",
   "CONGRATULATIONS!!! You have been randomly selected as the WINNER of our annual sweepstakes! To claim your $5,000 cash prize, click the link below and enter your bank details: http://bit.ly/pr1ze-claim This offer expires in 48 hours! ACT NOW! http://tinyurl.com/w1nner-verify"],
];

const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const pct = (p) => `${(p * 100).toFixed(1)}%`;
let model;

fetch("model.json")
  .then((r) => r.json())
  .then((m) => {
    model = m;
    $("acc").textContent = pct(m.accuracy);
    $("go").disabled = false;
    $("go").textContent = "Analyze email";
  })
  .catch(() => ($("go").textContent = "Model failed to load"));

document.querySelectorAll("[data-sample]").forEach((b) =>
  b.addEventListener("click", () => {
    const [s, body] = SAMPLES[b.dataset.sample];
    $("subject").value = s;
    $("body").value = body;
    if (model) run();
  })
);

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  run();
});

function run() {
  const subject = $("subject").value.trim();
  const body = $("body").value.trim();
  const out = $("result");
  if (!subject && !body) {
    out.className = "card result empty";
    out.innerHTML = `<p class="placeholder">Add a subject or body first.</p>`;
    return;
  }
  const r = predict(subject, body, model);
  const conf = r.isPhishing ? r.probability : 1 - r.probability;
  const f = r.features;
  const list = (items, cls = "") =>
    items.length ? items.map((i) => `<li class="${cls}">${esc(i)}</li>`).join("") : `<li class="none">None found</li>`;

  out.className = `card result ${r.isPhishing ? "bad" : "good"}`;
  out.innerHTML = `
    <p class="verdict-label">Verdict</p>
    <h2 class="verdict">${r.isPhishing ? "Likely phishing" : "Looks safe"}</h2>
    <div class="meter"><span style="width:${(r.probability * 100).toFixed(1)}%"></span></div>
    <p class="meter-cap">Phishing probability <strong>${pct(r.probability)}</strong> · confidence ${pct(conf)}</p>

    <div class="models">
      ${[["Random Forest", r.models.rf], ["Gradient Boosting", r.models.gb], ["Logistic Regression", r.models.lr]]
        .map(([n, p]) => `<div><span>${n}</span><strong>${pct(p)}</strong></div>`).join("")}
    </div>

    <h3>Signals</h3>
    <dl class="stats">
      <div><dt>Links</dt><dd>${f.url_count}</dd></div>
      <div><dt>Suspicious links</dt><dd>${f.suspicious_url_count}</dd></div>
      <div><dt>Keywords</dt><dd>${f.phishing_keyword_count}</dd></div>
      <div><dt>Urgency phrases</dt><dd>${f.urgency_score}</dd></div>
      <div><dt>Capitals</dt><dd>${pct(f.capital_ratio)}</dd></div>
      <div><dt>“!” marks</dt><dd>${f.exclamation_count}</dd></div>
    </dl>
    <h4>Trigger words</h4><ul class="tags">${list([...r.signals.keywords, ...r.signals.urgency])}</ul>
    <h4>Suspicious links</h4><ul class="links">${list(r.signals.suspiciousUrls, "warn")}</ul>`;
}
