// Vercel serverless function behind the app's Refresh button.
//   GET  /api/refresh -> is an update running? when did the last one finish?
//   POST /api/refresh -> start the "Refresh my stocks" GitHub workflow
// Needs a GitHub token in the Vercel env var GITHUB_TOKEN (fine-grained,
// this repo only, permission "Actions: Read and write"). It never leaves the server.
const REPO = process.env.REPO || "immortalcurry/stock-predictor";
const WORKFLOW = process.env.WORKFLOW || "daily-predict.yml";
const COOLDOWN_MIN = 10;

async function gh(path, init = {}) {
  const headers = {
    accept: "application/vnd.github+json",
    "x-github-api-version": "2022-11-28",
    "user-agent": "my-stocks-app",
    ...(init.headers || {}),
  };
  if (process.env.GITHUB_TOKEN) headers.authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
  return fetch(`https://api.github.com/repos/${REPO}${path}`, { ...init, headers });
}

async function latestRun() {
  const r = await gh(`/actions/workflows/${WORKFLOW}/runs?per_page=1`);
  if (!r.ok) throw new Error(`GitHub said ${r.status}`);
  const j = await r.json();
  return j.workflow_runs?.[0] || null;
}

async function describe(run) {
  if (!run) return { state: "none" };
  const base = { created_at: run.created_at, finished_at: run.updated_at, run_url: run.html_url };
  if (run.status !== "completed") {
    let step = "";
    try {
      const jr = await gh(`/actions/runs/${run.id}/jobs`);
      const jobs = (await jr.json()).jobs || [];
      const s = jobs.flatMap((j) => j.steps || []).find((x) => x.status === "in_progress");
      if (s) step = `Step: ${s.name}.`;
    } catch (e) { /* step name is optional */ }
    return { ...base, state: "running", message: step };
  }
  return { ...base, state: run.conclusion === "success" ? "done" : "failed" };
}

module.exports = async (req, res) => {
  res.setHeader("cache-control", "no-store");
  try {
    if (req.method === "GET") {
      return res.status(200).json(await describe(await latestRun()));
    }
    if (req.method !== "POST") return res.status(405).json({ ok: false, message: "Use GET or POST." });
    if (!process.env.GITHUB_TOKEN) {
      return res.status(200).json({ ok: false, state: "setup", message: "Refresh isn't set up yet: the GITHUB_TOKEN setting is missing in Vercel." });
    }
    const run = await latestRun();
    const info = await describe(run);
    if (info.state === "running") {
      return res.status(200).json({ ok: false, state: "running", message: "An update is already running." });
    }
    if (run) {
      const mins = (Date.now() - new Date(run.created_at).getTime()) / 60000;
      if (mins < COOLDOWN_MIN) {
        return res.status(200).json({ ok: false, state: "cooldown",
          message: `Updated ${Math.max(1, Math.round(mins))} min ago. Try again in ${Math.ceil(COOLDOWN_MIN - mins)} min.` });
      }
    }
    const d = await gh(`/actions/workflows/${WORKFLOW}/dispatches`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ ref: "main" }),
    });
    if (d.status === 204) return res.status(200).json({ ok: true, state: "started" });
    const why = d.status === 401 || d.status === 403 ? "the GitHub token was refused (expired or missing Actions permission)" : `GitHub said ${d.status}`;
    return res.status(200).json({ ok: false, state: "error", message: `Couldn't start the update: ${why}.` });
  } catch (e) {
    return res.status(200).json({ ok: false, state: "error", message: "Couldn't reach GitHub. Try again in a minute." });
  }
};
