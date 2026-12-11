import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from streamlit_gsheets import GSheetsConnection

st.set_page_config(page_title="IIT KGP Course & Elective Explorer", layout="wide")
st.title("IIT KGP All-Department Course & Elective Difficulty Explorer")
st.caption("Powered by historical MetaKGP Kronos grade distributions, K-Means profiling, and MetaKGP IQPS past papers.")

GRADE_POINTS = {"EX": 10, "A": 9, "B": 8, "C": 7, "D": 6, "P": 5, "F": 0}

def point_to_letter(score: float) -> str:
    if score >= 9.5: return "EX"
    if score >= 8.5: return "A"
    if score >= 7.5: return "B"
    if score >= 6.5: return "C"
    if score >= 5.5: return "D"
    if score >= 4.5: return "P"
    return "F"

@st.cache_data
def load_and_cluster_courses():
    url = "https://raw.githubusercontent.com/metakgp/kronos/main/data/final_grades.csv"
    df = pd.read_csv(url)
    code_col = df.columns[0]
    all_courses = df.dropna(subset=[code_col]).copy()

    all_courses["course_code"] = all_courses[code_col].astype(str).str.split("-", n=1).str[0].str.strip().str.upper()
    all_courses["course_name"] = all_courses[code_col].astype(str).str.split("-", n=1).str[1].fillna("UNKNOWN").str.strip()
    all_courses["dept"] = all_courses["course_code"].str[:2]

    grade_cols = ["EX", "A", "B", "C", "D", "P", "F"]

    all_courses["total_students"] = all_courses[grade_cols].sum(axis=1)
    all_courses = all_courses[all_courses["total_students"] >= 10].copy()
    all_courses["session_mean"] = sum(all_courses[g] * w for g, w in GRADE_POINTS.items()) / all_courses["total_students"]

    summary = all_courses.groupby(["course_code", "course_name", "dept"]).agg(
        semesters=("session", "count"),
        students=("total_students", "sum"),
        EX=("EX", "sum"), A=("A", "sum"), B=("B", "sum"),
        C=("C", "sum"), D=("D", "sum"), P=("P", "sum"), F=("F", "sum"),
        volatility=("session_mean", "std")
    ).reset_index()

    summary["volatility"] = summary["volatility"].fillna(0).round(2)
    summary["mean_grade"] = (sum(summary[g] * w for g, w in GRADE_POINTS.items()) / summary["students"]).round(2)

    # Compute exact historical grade standard deviation per course for Z-score grade prediction
    pts = np.array(list(GRADE_POINTS.values()))
    counts = summary[grade_cols].to_numpy()
    totals = summary["students"].to_numpy()
    means = (counts * pts).sum(axis=1) / totals
    variances = (counts * (pts - means[:, None]) ** 2).sum(axis=1) / totals
    summary["grade_std"] = np.maximum(np.sqrt(variances), 0.35).round(2)

    summary["top_grade_pct"] = (((summary["EX"] + summary["A"]) / summary["students"]) * 100).round(1)
    summary["fail_pct"] = ((summary["F"] / summary["students"]) * 100).round(1)
    summary["difficulty"] = ((10 - summary["mean_grade"]) * 1.6 + summary["fail_pct"] * 0.15).clip(1.0, 10.0).round(1)
    summary["iqps_url"] = "https://qp.metakgp.org/?query=" + summary["course_code"].str.lower()
    summary["label"] = summary["course_code"] + " - " + summary["course_name"]

    features = summary[["mean_grade", "top_grade_pct", "fail_pct", "volatility"]].fillna(0)
    X_scaled = StandardScaler().fit_transform(features)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    summary["cluster"] = kmeans.fit_predict(X_scaled)

    order = summary.groupby("cluster")["mean_grade"].mean().sort_values(ascending=False).index.tolist()
    names = {
        order[0]: "Chill & High-Scoring",
        order[1]: "Balanced / Fair Curve",
        order[2]: "Moderate / Effort-Heavy",
        order[3]: "Tough / High-Risk"
    }
    summary["profile"] = summary["cluster"].map(names)
    return summary

data = load_and_cluster_courses()
course_list = sorted(data["label"].tolist())

tab1, tab2, tab3, tab4 = st.tabs([
    "Side-by-Side Course Comparator",
    "All-KGP Elective & Course Leaderboard",
    "Academic Quotient & Grade Predictor",
    "Crowdsourced Elective Effort Ratings"
])

# --- TAB 1: COMPARATOR ---
with tab1:
    c1, c2 = st.columns(2)
    default_1 = next((i for i, x in enumerate(course_list) if "EC21201" in x), 0)
    default_2 = next((i for i, x in enumerate(course_list) if "HS20004" in x), 1)

    with c1:
        sel1 = st.selectbox("Select Course A (Search by code or name)", course_list, index=default_1)
        row1 = data[data["label"] == sel1].iloc[0]
        st.subheader(f"{row1['course_code']} ({row1['dept']})")
        st.info(f"ML Profile: **{row1['profile']}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean Grade", f"{row1['mean_grade']} / 10")
        m2.metric("EX + A Rate", f"{row1['top_grade_pct']}%")
        m3.metric("Difficulty", f"{row1['difficulty']} / 10")
        st.bar_chart(pd.Series([row1[g] for g in GRADE_POINTS.keys()], index=list(GRADE_POINTS.keys())))
        st.link_button("Open Past Question Papers (IQPS)", row1["iqps_url"])

    with c2:
        sel2 = st.selectbox("Select Course B (Search by code or name)", course_list, index=default_2)
        row2 = data[data["label"] == sel2].iloc[0]
        st.subheader(f"{row2['course_code']} ({row2['dept']})")
        st.info(f"ML Profile: **{row2['profile']}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean Grade", f"{row2['mean_grade']} / 10")
        m2.metric("EX + A Rate", f"{row2['top_grade_pct']}%")
        m3.metric("Difficulty", f"{row2['difficulty']} / 10")
        st.bar_chart(pd.Series([row2[g] for g in GRADE_POINTS.keys()], index=list(GRADE_POINTS.keys())))
        st.link_button("Open Past Question Papers (IQPS)", row2["iqps_url"])

# --- TAB 2: LEADERBOARD ---
with tab2:
    all_depts = sorted(data["dept"].unique().tolist())
    default_depts = [d for d in ["EC", "HS", "CS", "MA"] if d in all_depts]
    dept_filter = st.multiselect("Filter by Department Prefix (e.g., EC, HS, CS, MA, ME, EE)", all_depts, default=default_depts)
    prof_filter = st.multiselect("ML Course Profile", data["profile"].unique().tolist(), default=data["profile"].unique().tolist())

    active_depts = dept_filter if dept_filter else all_depts
    filtered = data[data["dept"].isin(active_depts) & data["profile"].isin(prof_filter)].sort_values("mean_grade", ascending=False)

    st.write(f"Showing **{len(filtered)}** courses")
    st.dataframe(
        filtered[["course_code", "course_name", "dept", "students", "mean_grade", "top_grade_pct", "fail_pct", "difficulty", "profile", "iqps_url"]],
        column_config={"iqps_url": st.column_config.LinkColumn("PYQs (IQPS)")},
        use_container_width=True,
        hide_index=True
    )

# --- TAB 3: ACADEMIC QUOTIENT & GRADE PREDICTOR ---
with tab3:
    st.subheader("KGP Academic Quotient (AQ) & Target Grade Predictor")
    st.caption("Enter 1 to 5 completed courses and the grades you earned. We standardize your performance against historical batch distributions to estimate your relative standing and predict your grade in a future course.")

    past_courses = st.multiselect(
        "Step 1: Select 1 to 5 completed courses you want to share",
        options=course_list,
        max_selections=5
    )

    z_records = []
    if past_courses:
        cols = st.columns(len(past_courses))
        for idx, c_label in enumerate(past_courses):
            c_row = data[data["label"] == c_label].iloc[0]
            with cols[idx]:
                g_earned = st.selectbox(
                    f"{c_row['course_code']} Grade",
                    options=list(GRADE_POINTS.keys()),
                    index=1,
                    key=f"pred_{c_row['course_code']}"
                )
                z_val = (GRADE_POINTS[g_earned] - c_row["mean_grade"]) / c_row["grade_std"]
                z_records.append((z_val, c_row["dept"], c_row["course_code"], g_earned, c_row["mean_grade"]))

    default_target = next((i for i, x in enumerate(course_list) if "HS30074" in x or "CS60050" in x), 0)
    target_label = st.selectbox(
        "Step 2: Select the new course or elective you plan to take",
        options=course_list,
        index=default_target
    )

    if past_courses and target_label:
        target = data[data["label"] == target_label].iloc[0]
        # Give 1.25x weight to completed courses from the same department
        weights = [1.25 if dept == target["dept"] else 1.0 for _, dept, _, _, _ in z_records]
        avg_z = float(np.average([z for z, _, _, _, _ in z_records], weights=weights))

        # Scaled Academic Quotient: 100 = campus average, 15 points = 1 SD
        aq_score = int(np.clip(round(100 + avg_z * 15), 55, 145))
        percentile = round(float(norm.cdf(avg_z)) * 100, 1)

        pred_pts = float(np.clip(target["mean_grade"] + avg_z * target["grade_std"], 0.0, 10.0))
        pred_grade = point_to_letter(pred_pts)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Academic Quotient", f"{aq_score}", f"{avg_z:+.2f}σ vs Batch Mean")
        m2.metric("Estimated Standing", f"Top {max(100 - percentile, 0.1):.1f}%", f"{percentile}th Percentile")
        m3.metric("Predicted Grade", f"{pred_grade} ({pred_pts:.2f}/10)", f"Course Mean: {target['mean_grade']}")
        m4.metric("Target Course Profile", target["profile"], f"Difficulty: {target['difficulty']} / 10")

        st.bar_chart(pd.Series([target[g] for g in GRADE_POINTS.keys()], index=list(GRADE_POINTS.keys())))
    elif not past_courses:
        st.info("Select at least one completed course above to compute your Academic Quotient and predicted grade.")

# --- TAB 4: CROWDSOURCED ELECTIVE DIFFICULTY ---
with tab4:
    st.subheader("Crowdsourced Elective Effort & Difficulty Tracker")
    st.caption("Historical Kronos grades measure grading strictness, not attendance or workload. Rate your Breadth, HSS, or Dept Electives to help fellow KGPians.")

    try:
        conn = st.connection("gsheets", type=GSheetsConnection)
        reviews = conn.read(worksheet="elective_reviews", ttl=60)
        gsheets_ready = True
    except Exception:
        gsheets_ready = False
        reviews = pd.DataFrame(columns=["timestamp", "course_code", "elective_type", "perceived_difficulty", "grade_received", "tags"])
        st.warning("Google Sheets connection not configured yet in Streamlit Secrets. Add your `gsheets` credentials in Streamlit Cloud Settings to enable live saving.")

    with st.form("elective_review_form", clear_on_submit=True):
        selected_course = st.selectbox("Select Elective / Course You Took", course_list)
        c1, c2, c3 = st.columns(3)
        etype = c1.selectbox("Elective Category", ["HSS", "Breadth", "Dept Elective", "Core"])
        diff_rating = c2.slider("Perceived Difficulty / Workload (1 = Chill, 10 = Brutal)", 1, 10, 5)
        grade_got = c3.selectbox("Grade Received (Optional — helps debias ratings)", ["Prefer not to say"] + list(GRADE_POINTS.keys()))

        tags = st.multiselect(
            "Quick Workload Tags",
            ["Chill Prof", "Strict Attendance", "PYQ Repeat", "Heavy Term Project", "Surprise Quizzes", "Easy EX/A"]
        )
        submitted = st.form_submit_button("Submit Anonymous Rating")

        if submitted:
            if not gsheets_ready:
                st.error("Cannot save yet: configure `[connections.gsheets]` in Streamlit Secrets first.")
            else:
                code = selected_course.split(" - ")[0]
                new_row = pd.DataFrame([{
                    "timestamp": datetime.now().isoformat(),
                    "course_code": code,
                    "elective_type": etype,
                    "perceived_difficulty": diff_rating,
                    "grade_received": grade_got,
                    "tags": ", ".join(tags)
                }])
                updated = pd.concat([reviews, new_row], ignore_index=True)
                conn.update(worksheet="elective_reviews", data=updated)
                st.success(f"Thank you! Your difficulty rating for **{code}** has been recorded.")

    if not reviews.empty:
        reviews["perceived_difficulty"] = pd.to_numeric(reviews["perceived_difficulty"], errors="coerce")
        agg = (
            reviews.dropna(subset=["perceived_difficulty"])
            .groupby("course_code")
            .agg(
                peer_reviews=("perceived_difficulty", "count"),
                peer_difficulty=("perceived_difficulty", "mean"),
                category=("elective_type", lambda x: x.mode().iloc[0] if not x.mode().empty else "Elective")
            )
            .reset_index()
        )
        agg["peer_difficulty"] = agg["peer_difficulty"].round(1)
        merged = data.merge(agg, on="course_code", how="inner")

        st.divider()
        st.markdown("### Kronos Grade Difficulty vs. Peer Effort Ratings")
        st.dataframe(
            merged[["course_code", "course_name", "category", "difficulty", "peer_difficulty", "peer_reviews", "mean_grade", "profile"]]
            .rename(columns={
                "difficulty": "Kronos Grade Difficulty (1-10)",
                "peer_difficulty": "Peer Effort Rating (1-10)",
                "peer_reviews": "Peer Reviews"
            }),
            use_container_width=True,
            hide_index=True
        )
