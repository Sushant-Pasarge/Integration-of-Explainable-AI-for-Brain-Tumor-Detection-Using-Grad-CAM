"""Shared dark-theme CSS for every page of the dashboard."""

from __future__ import annotations

CSS = """
<style>
:root {
  --accent: #7c3aed;
  --accent-2: #06b6d4;
  --good: #10b981;
  --warn: #f59e0b;
  --bad: #ef4444;
  --ink: #e6e7ee;
  --ink-soft: #b8c0d6;
  --ink-faint: #94a3b8;
  --border: rgba(255, 255, 255, 0.08);
}

.block-container { padding-top: 1.1rem; max-width: 1280px; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
hr { border-color: var(--border); }

/* ---------- Hero ---------- */
.hero {
  border: 1px solid rgba(124, 58, 237, 0.35);
  border-radius: 18px;
  padding: 26px 30px;
  margin-bottom: 14px;
  background:
    radial-gradient(circle at 100% 0%, rgba(6, 182, 212, 0.18), transparent 55%),
    linear-gradient(120deg, rgba(124, 58, 237, 0.22), rgba(6, 182, 212, 0.08));
}
.hero .eyebrow {
  display: inline-block;
  font-size: 0.7rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: #a5b4fc;
  font-weight: 700;
  margin-bottom: 8px;
}
.hero h1 {
  font-size: 2.1rem;
  line-height: 1.15;
  margin: 0 0 8px 0;
  background: linear-gradient(90deg, #e9d5ff, #a5f3fc);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.hero p { margin: 0; color: var(--ink-soft); max-width: 820px; line-height: 1.6; }
@media (max-width: 640px) {
  .hero { padding: 20px; }
  .hero h1 { font-size: 1.55rem; }
}

/* ---------- Banners ---------- */
.disclaimer-banner {
  background: rgba(245, 158, 11, 0.08);
  border-left: 3px solid var(--warn);
  padding: 9px 14px;
  border-radius: 6px;
  font-size: 0.85rem;
  color: #fcd34d;
  margin-bottom: 18px;
  line-height: 1.55;
}
.ood-banner {
  background: rgba(239, 68, 68, 0.10);
  border-left: 3px solid var(--bad);
  padding: 12px 16px;
  border-radius: 8px;
  font-size: 0.92rem;
  color: #fecaca;
  margin: 8px 0 18px 0;
  line-height: 1.5;
}
.ood-banner em { color: #fca5a5; font-style: normal; font-weight: 600; }

/* ---------- Section headings ---------- */
.section-title {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 1.1rem;
  font-weight: 600;
  color: #f1f1f6;
  margin: 26px 0 6px 0;
}
.section-title .step {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  background: linear-gradient(135deg, var(--accent), var(--accent-2));
  color: white;
  border-radius: 50%;
  font-size: 0.82rem;
  font-weight: 700;
  flex: 0 0 auto;
}
.section-title .ico { font-size: 1.05rem; flex: 0 0 auto; }
.section-lead {
  color: var(--ink-soft);
  font-size: 0.92rem;
  line-height: 1.65;
  margin: 0 0 12px 0;
  max-width: 900px;
}

/* ---------- Cards ---------- */
.card {
  background: linear-gradient(165deg, rgba(124, 58, 237, 0.10), rgba(6, 182, 212, 0.04));
  border: 1px solid rgba(124, 58, 237, 0.25);
  border-radius: 14px;
  padding: 16px 18px;
  height: 100%;
  margin-bottom: 12px;
  transition: border-color 0.2s ease, transform 0.2s ease;
}
.card:hover { border-color: rgba(124, 58, 237, 0.5); }
.card .card-icon { font-size: 1.25rem; margin-bottom: 6px; }
.card h4 { margin: 0 0 6px 0; font-size: 0.98rem; color: #f3f4f8; }
.card p { margin: 0; font-size: 0.87rem; color: var(--ink-soft); line-height: 1.55; }
.card .card-foot { margin-top: 10px; font-size: 0.78rem; color: var(--ink-faint); }

/* ---------- Stat cards ---------- */
.stat {
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 16px;
  height: 100%;
  margin-bottom: 10px;
}
.stat .label {
  font-size: 0.72rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--ink-faint);
  font-weight: 700;
}
.stat .value {
  font-size: 1.7rem;
  font-weight: 700;
  line-height: 1.35;
  background: linear-gradient(90deg, #c4b5fd, #67e8f9);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  font-variant-numeric: tabular-nums;
}
.stat .sub { font-size: 0.78rem; color: var(--ink-soft); line-height: 1.45; }

/* ---------- Badges ---------- */
.badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.badge-ok { background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.35); }
.badge-pending { background: rgba(245, 158, 11, 0.12); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }
.badge-info { background: rgba(6, 182, 212, 0.12); color: #67e8f9; border: 1px solid rgba(6, 182, 212, 0.35); }
.badge-training { background: rgba(6, 182, 212, 0.12); color: #67e8f9; border: 1px solid rgba(6, 182, 212, 0.35); }
.badge-failed { background: rgba(239, 68, 68, 0.12); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.35); }

/* ---------- Pending panels ---------- */
.pending {
  border: 1px dashed rgba(245, 158, 11, 0.45);
  background: rgba(245, 158, 11, 0.05);
  border-radius: 14px;
  padding: 16px 18px;
  margin: 6px 0 14px 0;
}
.pending-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
.pending-title { font-weight: 700; color: #fde68a; font-size: 0.98rem; }
.pending p { margin: 0 0 8px 0; font-size: 0.87rem; color: #d8d4c5; line-height: 1.6; }
.pending ul { margin: 0; padding-left: 18px; font-size: 0.85rem; color: #cfcabb; line-height: 1.65; }

/* ---------- Prediction card ---------- */
.pred-card {
  background: rgba(124, 58, 237, 0.08);
  border: 1px solid rgba(124, 58, 237, 0.35);
  border-radius: 14px;
  padding: 18px 22px;
  margin-bottom: 14px;
}
.pred-card .label-tag {
  display: inline-block;
  background: linear-gradient(90deg, var(--accent), var(--accent-2));
  color: white;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 0.74rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  font-weight: 700;
  margin-bottom: 8px;
}
.pred-card h2 { margin: 4px 0 10px 0; font-size: 1.9rem; }
.pred-card .conf { font-size: 0.9rem; color: var(--ink-soft); margin-bottom: 6px; }
.pred-card .conf-val { font-size: 2.3rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }
.pred-card .desc { color: #c8cfde; font-size: 0.88rem; margin-top: 12px; line-height: 1.5; }

/* ---------- Probability bars ---------- */
.prob-row { display: flex; align-items: center; gap: 12px; margin: 6px 0; font-size: 0.9rem; }
.prob-row .name { width: 110px; color: #d6dbeb; }
.prob-row .bar { flex: 1; background: rgba(255, 255, 255, 0.06); border-radius: 999px; height: 10px; overflow: hidden; }
.prob-row .bar > div { height: 100%; border-radius: 999px; transition: width 0.6s cubic-bezier(0.22, 1, 0.36, 1); }
.prob-row .pct { width: 58px; text-align: right; color: var(--ink-soft); font-variant-numeric: tabular-nums; }

/* ---------- Imagery ---------- */
div[data-testid="stImage"] img { border-radius: 12px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4); }
.sample-card { text-align: center; }

/* ---------- Inputs ---------- */
div[data-testid="stFileUploader"] section {
  border: 2px dashed rgba(124, 58, 237, 0.4);
  border-radius: 12px;
  background: rgba(124, 58, 237, 0.04);
  transition: border-color 0.2s, background 0.2s;
}
div[data-testid="stFileUploader"] section:hover {
  border-color: var(--accent);
  background: rgba(124, 58, 237, 0.08);
}

div.stButton > button[kind="primary"] { background: linear-gradient(90deg, var(--accent), var(--accent-2)); border: none; }
div.stDownloadButton > button {
  background: linear-gradient(90deg, var(--accent), var(--accent-2));
  border: none;
  color: white;
  font-weight: 600;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
.side-brand { display: flex; align-items: center; gap: 10px; padding: 2px 0 10px 0; }
.side-brand .mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 11px;
  font-size: 1.15rem;
  background: linear-gradient(135deg, var(--accent), var(--accent-2));
}
.side-brand .name { font-weight: 700; font-size: 0.98rem; line-height: 1.2; }
.side-brand .sub { font-size: 0.74rem; color: var(--ink-faint); letter-spacing: 0.04em; }
.side-note { font-size: 0.76rem; color: var(--ink-faint); line-height: 1.5; }

/* ---------- Misc ---------- */
.note { font-size: 0.8rem; color: var(--ink-faint); line-height: 1.6; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 14px 0; }
.chip {
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 0.78rem;
  color: var(--ink-soft);
}
.provenance {
  border-left: 3px solid rgba(6, 182, 212, 0.6);
  background: rgba(6, 182, 212, 0.06);
  border-radius: 6px;
  padding: 10px 14px;
  font-size: 0.84rem;
  color: #b9eaf5;
  line-height: 1.6;
  margin: 10px 0 16px 0;
}
</style>
"""
