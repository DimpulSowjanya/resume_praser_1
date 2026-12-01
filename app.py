import copy
import hashlib
import json
import os
import re
from datetime import datetime

import pandas as pd
import streamlit as st

import resume_engine as engine

CSV_FILE_PATH = os.path.join("data", "parsed_resumes.csv")
os.makedirs("data", exist_ok=True)

st.set_page_config(page_title="Enterprise AI Recruiting Platform", layout="wide")
st.title("🛡️ Enterprise AI Recruitment & Verifiable Scoring Platform")
st.markdown("### Production-Grade ATS: Defeating AI Hallucinations with Ground-Truth Citations")

# --------------------------------------------------------------------------
# Data layer
# --------------------------------------------------------------------------
COLUMNS = {
    "candidate_id": "", "candidate_name": "Unknown Candidate", "email": "N/A", "phone": "N/A",
    "linkedin": "", "github": "", "location": "N/A", "current_role": "N/A",
    "experience_years": 0.0, "exp_detail": "", "highest_education": "N/A", "match_score": 0,
    "recommendation": "", "skills_match_pct": float("nan"), "must_have_met": "",
    "top_skills": "", "skills_gap_matrix": "[]", "score_breakdown": "{}", "score_notes": "",
    "strengths": "", "concerns": "", "fit_explanation": "", "interview_questions": "",
    "interview_email_draft": "", "shortlisted": False, "source_file": "", "processed_at": "",
    "jd_label": "",
}
NUMERIC = ["experience_years", "match_score", "skills_match_pct"]
STRENGTH_ICON = {"demonstrated": "✅", "listed": "🟡", "missing": "❌"}


def make_id(name, email, source_file):
    key = email.lower() if "@" in (email or "") else f"{name}|{source_file}".lower()
    return hashlib.md5(key.encode()).hexdigest()[:10]


def parse_json_list(value):
    try:
        data = json.loads(value)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def parse_json_dict(value):
    try:
        data = json.loads(value)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def norm_skill(s):
    """Old CSV rows have no 'strength'/'importance'; fill them in."""
    s = dict(s)
    s.setdefault("importance", "preferred")
    if "strength" not in s:
        s["strength"] = "demonstrated" if s.get("is_possessed") else "missing"
    return s


def empty_df():
    return pd.DataFrame(columns=list(COLUMNS))


def load_pipeline():
    if not os.path.exists(CSV_FILE_PATH) or os.path.getsize(CSV_FILE_PATH) == 0:
        return empty_df()
    try:
        df = pd.read_csv(CSV_FILE_PATH, dtype=str, keep_default_na=False)
    except Exception:
        return empty_df()

    for col, default in COLUMNS.items():
        if col not in df.columns:
            df[col] = "" if isinstance(default, str) else default
    df = df[list(COLUMNS)].copy()

    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["match_score"] = df["match_score"].fillna(0).astype(int)
    df["experience_years"] = df["experience_years"].fillna(0.0)
    df["shortlisted"] = df["shortlisted"].astype(str).str.lower().isin(["true", "1", "yes"])

    for i, row in df.iterrows():
        if not row["candidate_id"]:
            df.at[i, "candidate_id"] = make_id(row["candidate_name"], row["email"], row["source_file"])
        if pd.isna(row["skills_match_pct"]):
            skills = parse_json_list(row["skills_gap_matrix"])
            df.at[i, "skills_match_pct"] = (100.0 * sum(1 for s in skills if s.get("is_possessed")) / len(skills)) if skills else 0.0
    for col in ["current_role", "location", "highest_education", "email", "phone"]:
        df[col] = df[col].replace("", "N/A")
    df["recommendation"] = df["match_score"].map(engine.recommendation_for)
    return df.drop_duplicates("candidate_id", keep="last").reset_index(drop=True)


def save_pipeline(df):
    df[list(COLUMNS)].to_csv(CSV_FILE_PATH, index=False)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_models():
    try:
        return engine.list_chat_models() or engine.FALLBACK_MODELS
    except Exception:
        return engine.FALLBACK_MODELS


# --------------------------------------------------------------------------
# Report builders
# --------------------------------------------------------------------------
def candidate_report_md(c):
    skills = [norm_skill(s) for s in parse_json_list(c["skills_gap_matrix"])]
    lines = [
        f"# Candidate Report: {c['candidate_name']}", "",
        f"- **Match score:** {c['match_score']}% ({c['recommendation']})",
        f"- **Scored against:** {c['jd_label'] or 'n/a'}",
        f"- **Email / Phone:** {c['email']} / {c['phone']}",
        f"- **Current role:** {c['current_role']}  |  **Location:** {c['location']}",
        f"- **Experience:** {c['exp_detail'] or str(c['experience_years']) + ' yrs'}  |  **Education:** {c['highest_education']}",
        "", "## How the score was calculated", *[f"- {x}" for x in c["score_notes"].splitlines() if x],
        "", "## Skills & Evidence (quotes are copied directly from the resume)",
    ]
    for s in skills:
        lines.append(f"- {STRENGTH_ICON[s['strength']]} **{s.get('skill_name')}** ({s['importance']}, {s['strength']}) — \"{s.get('exact_resume_quote')}\"")
    lines += ["", "## Strengths", *[f"- {x}" for x in c["strengths"].splitlines() if x],
              "", "## Concerns", *[f"- {x}" for x in c["concerns"].splitlines() if x],
              "", "## Fit Summary", c["fit_explanation"],
              "", "## Suggested Interview Questions", c["interview_questions"]]
    return "\n".join(lines)


def summary_report_md(df, top_n):
    lines = [f"# Hiring Shortlist Report — {datetime.now():%Y-%m-%d}", "",
             "| Rank | Candidate | Score | Must-haves | Experience | Verdict |", "|---|---|---|---|---|---|"]
    for rank, (_, r) in enumerate(df.head(top_n).iterrows(), 1):
        lines.append(f"| {rank} | {r['candidate_name']} | {r['match_score']}% | {r['must_have_met'] or 'n/a'} | "
                     f"{r['experience_years']} yrs | {r['recommendation']} |")
    return "\n".join(lines)


def link(label, url):
    if not url:
        return ""
    return f"[{label}]({url if url.startswith('http') else 'https://' + url})"


# --------------------------------------------------------------------------
# Sidebar: inputs
# --------------------------------------------------------------------------
st.sidebar.header("📥 Upload Pipeline")
job_desc_input = st.sidebar.text_area(
    "Paste Target Job Description:",
    placeholder="Paste hiring requirements. The more specific the JD, the more accurate the ranking.", height=180)
must_have_input = st.sidebar.text_input(
    "⭐ Must-have skills (optional, comma-separated):", placeholder="Python, SQL, React")
uploaded_files = st.sidebar.file_uploader("Upload PDF Resumes", type=["pdf"], accept_multiple_files=True)

with st.sidebar.expander("⚙️ Settings"):
    models = fetch_models()
    default_index = models.index(engine.DEFAULT_MODEL) if engine.DEFAULT_MODEL in models else 0
    model_choice = st.selectbox("AI model", models, index=default_index)
    mode = st.radio("When processing", ["Add to existing pipeline", "Replace pipeline"])
    force_refresh = st.checkbox("Ignore cache (re-ask the AI)", help="Normally identical inputs reuse saved AI answers, which keeps results consistent.")
    if st.button("Clear AI cache"):
        engine.clear_cache()
        st.success("Cache cleared.")

analyze_clicked = st.sidebar.button("🔍 1. Analyze job description")
process_clicked = st.sidebar.button("🚀 2. Process & Rank Pipeline", type="primary")


def get_criteria(force=False):
    """Criteria are derived ONCE per JD+must-haves, kept (with user edits) in session."""
    key = engine.hash_text(job_desc_input, must_have_input, model_choice)
    cur = st.session_state.get("criteria")
    if cur and cur.get("_key") == key and not force:
        return cur
    crit = engine.derive_criteria(job_desc_input, must_have_input, model_choice, force)
    crit["_key"] = key
    crit["_orig"] = copy.deepcopy(crit["skills"])   # editor always starts from the original
    st.session_state["criteria"] = crit
    return crit


if analyze_clicked or process_clicked:
    st.session_state["messages"] = []
    if not engine.has_api_key():
        st.session_state["messages"].append(("error", "GROQ_API_KEY is missing. Add it to the .env file and restart."))
    elif process_clicked and not uploaded_files:
        st.session_state["messages"].append(("warning", "Upload at least one PDF resume first."))
    else:
        if not job_desc_input.strip() and not must_have_input.strip():
            st.session_state["messages"].append(("warning", "No job description given - using generic software-developer criteria. Paste a real JD for accurate ranking."))
        try:
            with st.sidebar:
                with st.spinner("Extracting scoring criteria..."):
                    crit = get_criteria(force=force_refresh and analyze_clicked)
            if analyze_clicked:
                st.session_state["messages"].append(("success", "Criteria ready - review them in the main panel, edit if needed, then click Process."))
        except Exception as e:  # noqa: BLE001
            crit = None
            st.session_state["messages"].append(("error", f"Could not analyze the job description: {e}"))

        if process_clicked and crit:
            base = load_pipeline() if mode.startswith("Add") else empty_df()
            old_shortlist = dict(zip(base["candidate_id"], base["shortlisted"]))
            new_rows, bar = [], st.sidebar.progress(0.0, text="Starting...")
            for i, f in enumerate(uploaded_files):
                bar.progress(i / len(uploaded_files), text=f"Analyzing {f.name} ({i + 1}/{len(uploaded_files)})")
                try:
                    row = engine.process_resume(f, crit, model_choice, force_refresh)
                    row["source_file"] = f.name
                    row["candidate_id"] = make_id(row["candidate_name"], row["email"], f.name)
                    row["shortlisted"] = old_shortlist.get(row["candidate_id"], False)
                    row["processed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    new_rows.append(row)
                except Exception as e:  # noqa: BLE001
                    st.session_state["messages"].append(("error", f"Failed processing {f.name}: {e}"))
            bar.progress(1.0, text="Done")
            if new_rows:
                combined = pd.concat([base, pd.DataFrame(new_rows)], ignore_index=True)
                combined = combined.drop_duplicates("candidate_id", keep="last")
                save_pipeline(combined)
                st.session_state["messages"].append(("success", f"Successfully evaluated {len(new_rows)} profile(s)!"))

for kind, text in st.session_state.get("messages", []):
    getattr(st.sidebar, kind)(text)

with st.sidebar.expander("🗑️ Manage data"):
    confirm = st.checkbox("I want to delete the whole pipeline")
    if st.button("Clear pipeline", disabled=not confirm):
        if os.path.exists(CSV_FILE_PATH):
            os.remove(CSV_FILE_PATH)
        st.session_state["messages"] = []
        st.rerun()
    st.caption("Data is stored locally in data/ and contains personal information.")

# --------------------------------------------------------------------------
# Scoring criteria (editable) + method explainer
# --------------------------------------------------------------------------
crit = st.session_state.get("criteria")
if crit:
    with st.expander(f"🎯 Scoring criteria for: {crit['role_title']}  (editable - every candidate is scored against exactly this)", expanded=not os.path.exists(CSV_FILE_PATH)):
        sdf = pd.DataFrame([{"skill": s["name"], "aliases": ", ".join(s["aliases"]), "importance": s["importance"]}
                            for s in crit["_orig"]])
        edited_skills = st.data_editor(
            sdf, num_rows="dynamic", hide_index=True, use_container_width=True, key=f"crit_{crit['_key']}",
            column_config={"skill": "Skill", "aliases": "Also counts as (aliases)",
                           "importance": st.column_config.SelectboxColumn("Importance", options=["must", "preferred"], required=True)})
        cc1, cc2 = st.columns(2)
        crit["min_years"] = cc1.number_input("Required years of experience", 0.0, 40.0, float(crit["min_years"]), 0.5)
        levels = list(engine.EDU_LEVELS)
        crit["education_level"] = cc2.selectbox("Required education", levels, index=levels.index(crit["education_level"]))
        new_skills = []
        for _, r in edited_skills.iterrows():
            if str(r.get("skill", "")).strip():
                new_skills.append({"name": str(r["skill"]).strip(),
                                   "aliases": engine.split_list(str(r.get("aliases") or "")),
                                   "importance": r.get("importance") or "preferred"})
        if new_skills:
            crit["skills"] = new_skills
        st.caption("Changes apply to the **next** Process run. Re-process resumes after editing so all candidates use the same criteria.")

with st.expander("ℹ️ How scoring works (why results are consistent)"):
    st.markdown(
        "- **Criteria** are extracted once from the job description and shown above - you can edit them.\n"
        "- **Skills are matched by code** against the PDF text (with aliases). Evidence quotes are copied straight from the resume, so they can't be invented.\n"
        "  - ✅ *demonstrated* = used in a real sentence or mentioned multiple times (100%)\n"
        "  - 🟡 *listed* = appears only once in a skills list (60%)\n"
        "  - ❌ *missing* = not found (0%)\n"
        "- **Score = 70% skills (must-have ×3, preferred ×1) + 20% experience + 10% education.**\n"
        "- A candidate missing a must-have skill is **capped** (74 max; 59 max if more than half are missing).\n"
        "- Experience is calculated from dated jobs (overlaps merged; internships count 50%).\n"
        "- The AI only extracts facts and writes the summary/questions/email. It never decides the score, and answers are cached, so the same resume + criteria always gives the same score.")

# --------------------------------------------------------------------------
# Main dashboard
# --------------------------------------------------------------------------
df = load_pipeline()

if df.empty:
    st.markdown("### 📋 System Status Dashboard")
    st.info("No candidates processed yet. Paste a job description, click **Analyze**, then upload resumes and click **Process & Rank**.")
    st.stop()

df = df.sort_values(["match_score", "skills_match_pct", "candidate_name"], ascending=[False, False, True]).reset_index(drop=True)

labels_in_use = [x for x in df["jd_label"].unique() if x]
if len(labels_in_use) > 1:
    st.warning("⚠️ These candidates were scored against **different criteria** (" + "; ".join(labels_in_use) +
               "). Scores are not directly comparable - re-process everyone with **Replace pipeline** for a fair ranking.")

tab_board, tab_deep, tab_compare, tab_export = st.tabs(
    ["📊 Leaderboard", "🔍 Candidate Deep-Dive", "⚖️ Compare", "📥 Export"])

# ---------------------------- Leaderboard ----------------------------------
with tab_board:
    shortlist_cut = st.slider("Shortlist threshold (score)", 0, 100, 70)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Pipeline Size", len(df))
    col2.metric("Highest Match Fit", f"{df['match_score'].max()}%")
    col3.metric("Average Quality Score", f"{int(df['match_score'].mean())}%")
    col4.metric(f"Score ≥ {shortlist_cut}", int((df["match_score"] >= shortlist_cut).sum()))
    col5.metric("Manually Shortlisted", int(df["shortlisted"].sum()))

    with st.expander("🔎 Filters"):
        f1, f2, f3, f4 = st.columns(4)
        min_score = f1.slider("Min score", 0, 100, 0)
        min_exp = f2.slider("Min experience (yrs)", 0.0, float(max(df["experience_years"].max(), 1.0)), 0.0)
        search = f3.text_input("Search name / skill / role")
        only_short = f4.toggle("Shortlisted only")

    fdf = df[(df["match_score"] >= min_score) & (df["experience_years"] >= min_exp)]
    if search.strip():
        hay = (fdf["candidate_name"] + " " + fdf["top_skills"] + " " + fdf["current_role"] + " " +
               fdf["skills_gap_matrix"]).str.lower()
        fdf = fdf[hay.str.contains(re.escape(search.strip().lower()))]
    if only_short:
        fdf = fdf[fdf["shortlisted"]]

    st.markdown("### 📊 Candidate Screener Matrix")
    st.caption("Tick **Shortlist** to save your picks. Sorted by score, ties broken by skills match.")
    if fdf.empty:
        st.warning("No candidates match the current filters.")
    else:
        cols = ["shortlisted", "candidate_name", "match_score", "recommendation", "must_have_met", "skills_match_pct",
                "experience_years", "highest_education", "current_role", "email", "phone"]
        view = fdf.set_index("candidate_id")[cols]
        edited = st.data_editor(
            view, use_container_width=True, hide_index=True, key="leaderboard",
            disabled=[c for c in cols if c != "shortlisted"],
            column_config={
                "shortlisted": st.column_config.CheckboxColumn("Shortlist"),
                "candidate_name": "Candidate",
                "match_score": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%d%%"),
                "recommendation": "Verdict", "must_have_met": "Must-haves",
                "skills_match_pct": st.column_config.ProgressColumn("Skills found", min_value=0, max_value=100, format="%d%%"),
                "experience_years": st.column_config.NumberColumn("Exp (yrs)", format="%.1f"),
                "highest_education": "Education", "current_role": "Role", "email": "Email", "phone": "Phone",
            })
        changed = edited.index[edited["shortlisted"] != view["shortlisted"]]
        if len(changed):
            for cid in changed:
                df.loc[df["candidate_id"] == cid, "shortlisted"] = bool(edited.loc[cid, "shortlisted"])
            save_pipeline(df)
            st.rerun()

        st.markdown("#### 🏆 Score Leaderboard")
        st.bar_chart(fdf.set_index("candidate_name")["match_score"], use_container_width=True)

# ---------------------------- Deep dive ------------------------------------
with tab_deep:
    st.markdown("### 🔍 Deep-Dive Interactive Verification Profile")
    labels = {r.candidate_id: f"{r.candidate_name} — {r.match_score}%" for r in df.itertuples()}
    selected_id = st.selectbox("Select Candidate Profile to Audit:", list(labels), format_func=labels.get)
    c = df[df["candidate_id"] == selected_id].iloc[0].to_dict()

    skills = [norm_skill(s) for s in parse_json_list(c["skills_gap_matrix"])]
    skills_df = pd.DataFrame(skills) if skills else pd.DataFrame(
        [{"skill_name": "N/A", "is_possessed": False, "exact_resume_quote": "No data", "strength": "missing", "importance": "preferred"}])
    breakdown = parse_json_dict(c["score_breakdown"])

    st.markdown(f"## {c['candidate_name']}  {c['recommendation']}")
    bits = [f"✉️ {c['email']}", f"📞 {c['phone']}", link("LinkedIn", c["linkedin"]), link("GitHub", c["github"])]
    st.markdown("  •  ".join(b for b in bits if b))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Match score", f"{c['match_score']}%")
    m2.metric("Must-haves met", c["must_have_met"] or "n/a")
    m3.metric("Skills found", f"{int(c['skills_match_pct'])}%")
    m4.metric("Experience", f"{c['experience_years']} yrs")
    m5.metric("Shortlisted", "Yes ⭐" if c["shortlisted"] else "No")
    st.caption(f"🎓 {c['highest_education']}  |  💼 {c['current_role']}  |  📍 {c['location']}  |  📄 {c['source_file']}  |  🎯 {c['jd_label'] or 'n/a'}")

    if breakdown:
        with st.expander("🧮 How this score was calculated", expanded=True):
            b1, b2, b3 = st.columns(3)
            b1.metric("Skills (70% weight)", f"{breakdown.get('skills', 0)}%")
            b2.metric("Experience (20%)", f"{breakdown.get('experience', 0)}%")
            b3.metric("Education (10%)", f"{breakdown.get('education', 0)}%")
            for line in [x for x in c["score_notes"].splitlines() if x]:
                st.markdown(f"- {line}")
            if c["exp_detail"]:
                st.markdown(f"- Work history parsed: **{c['exp_detail']}**")

    layout_col1, layout_col2 = st.columns(2)

    with layout_col1:
        st.markdown(f"#### 🛡️ Verified Ground-Truth Citations: **{c['candidate_name']}**")
        st.caption("Anti-Hallucination Audit: skills are matched by code and every quote is copied directly from the candidate's PDF text.")
        for _, row in skills_df.iterrows():
            tag = "must-have" if row.get("importance") == "must" else "preferred"
            if row["strength"] == "demonstrated":
                st.success(f"✅ **{row['skill_name']}** — *Verified Match* ({tag})\n\n> **Resume Citation:** \"{row['exact_resume_quote']}\"")
            elif row["strength"] == "listed":
                st.warning(f"🟡 **{row['skill_name']}** — *Listed only, not shown in use* ({tag})\n\n> **Resume Citation:** \"{row['exact_resume_quote']}\"")
            else:
                st.error(f"❌ **{row['skill_name']}** — *Missing Requirement* ({tag})\n\n> Log: {row['exact_resume_quote']}")

        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("##### 💪 Strengths")
            for s in [x for x in c["strengths"].splitlines() if x] or ["—"]:
                st.markdown(f"- {s}")
        with sc2:
            st.markdown("##### 🚩 Concerns / Red Flags")
            for s in [x for x in c["concerns"].splitlines() if x] or ["—"]:
                st.markdown(f"- {s}")

        st.markdown("##### 📄 Executive Fit Summary")
        st.info(c["fit_explanation"])

    with layout_col2:
        st.markdown("#### 🎯 Skills Match Target Analytics")
        visual_df = skills_df.copy()
        visual_df["Status"] = visual_df["strength"].map({"demonstrated": "Demonstrated", "listed": "Listed only", "missing": "Missing Gap"})
        visual_df["Match strength"] = visual_df["strength"].map({"demonstrated": 1.0, "listed": 0.6, "missing": 0.0})
        st.bar_chart(data=visual_df, x="skill_name", y="Match strength", color="Status", use_container_width=True)

        if c["top_skills"]:
            st.markdown("##### 🧰 Skills found in resume")
            st.write(c["top_skills"])

        st.markdown("#### ❓ Suggested Interview Questions")
        st.text_area("Tailored to this candidate's gaps and strengths:", value=c["interview_questions"],
                     height=200, key=f"q_{selected_id}")

        st.markdown("#### ✉️ Contextual Outreach Copy Suite")
        st.text_area("Auto-Drafted Communications:", value=c["interview_email_draft"], height=230, key=f"e_{selected_id}")

    safe = c["candidate_name"].replace(" ", "_")
    b1, b2, b3 = st.columns(3)
    b1.download_button("📄 Download candidate report (.md)", candidate_report_md(c), file_name=f"{safe}_report.md", mime="text/markdown")
    b2.download_button("✉️ Download email draft (.txt)", c["interview_email_draft"], file_name=f"{safe}_email.txt")
    if b3.button("🗑️ Remove this candidate"):
        save_pipeline(df[df["candidate_id"] != selected_id])
        st.rerun()

# ---------------------------- Compare --------------------------------------
with tab_compare:
    st.markdown("### ⚖️ Side-by-Side Candidate Comparison")
    ids = st.multiselect("Pick 2–4 candidates", list(labels), default=list(labels)[:2],
                         format_func=labels.get, max_selections=4)
    if len(ids) < 2:
        st.info("Select at least two candidates to compare.")
    else:
        sel = df[df["candidate_id"].isin(ids)].set_index("candidate_id").loc[ids]
        names = list(sel["candidate_name"])
        table = pd.DataFrame({
            "Match score": [f"{v}%" for v in sel["match_score"]],
            "Verdict": sel["recommendation"].values,
            "Must-haves met": sel["must_have_met"].values,
            "Skills found": [f"{int(v)}%" for v in sel["skills_match_pct"]],
            "Experience": [x or f"{y} yrs" for x, y in zip(sel["exp_detail"], sel["experience_years"])],
            "Education": sel["highest_education"].values,
            "Current role": sel["current_role"].values,
        }, index=names).T
        st.dataframe(table, use_container_width=True)

        grid = {}
        for cid, name in zip(ids, names):
            for s in map(norm_skill, parse_json_list(sel.loc[cid, "skills_gap_matrix"])):
                grid.setdefault(s["skill_name"].strip().title(), {})[name] = STRENGTH_ICON[s["strength"]]
        if grid:
            st.markdown("#### Skills matrix  (✅ demonstrated · 🟡 listed only · ❌ missing)")
            st.dataframe(pd.DataFrame(grid).T.reindex(columns=names).fillna("—"), use_container_width=True)
        best = sel["match_score"].idxmax()
        st.success(f"🏆 Highest match: **{sel.loc[best, 'candidate_name']}** ({sel.loc[best, 'match_score']}%)")

# ---------------------------- Export ---------------------------------------
with tab_export:
    st.markdown("### 📥 Export Reports")
    top_n = st.number_input("Top N for the shortlist report", 1, max(len(df), 1), min(5, len(df)))
    e1, e2 = st.columns(2)
    e1.download_button("📥 Export Current Pipeline Report (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="ai_recruitment_matrix.csv", mime="text/csv")
    e1.download_button("⭐ Export shortlisted only (CSV)", df[df["shortlisted"]].to_csv(index=False).encode("utf-8"),
                       file_name="shortlisted_candidates.csv", mime="text/csv", disabled=not df["shortlisted"].any())
    e2.download_button("📝 Top-N summary report (.md)", summary_report_md(df, int(top_n)),
                       file_name="hiring_summary.md", mime="text/markdown")
    e2.download_button("🧾 Full pipeline (JSON)", df.to_json(orient="records", indent=2),
                       file_name="pipeline.json", mime="application/json")