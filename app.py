import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="IIT KGP Course & Elective Explorer", layout="wide")
st.title("IIT KGP All-Department Course & Elective Difficulty Explorer")
st.caption("Powered by historical MetaKGP Kronos grade distributions, K-Means profiling, and MetaKGP IQPS past papers.")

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
    weights = {"EX": 10, "A": 9, "B": 8, "C": 7, "D": 6, "P": 5, "F": 0}

    all_courses["total_students"] = all_courses[grade_cols].sum(axis=1)
    all_courses = all_courses[all_courses["total_students"] >= 10].copy()
    all_courses["session_mean"] = sum(all_courses[g] * w for g, w in weights.items()) / all_courses["total_students"]

    summary = all_courses.groupby(["course_code", "course_name", "dept"]).agg(
        semesters=("session", "count"),
        students=("total_students", "sum"),
        EX=("EX", "sum"), A=("A", "sum"), B=("B", "sum"),
        C=("C", "sum"), D=("D", "sum"), P=("P", "sum"), F=("F", "sum"),
        volatility=("session_mean", "std")
    ).reset_index()

    summary["volatility"] = summary["volatility"].fillna(0).round(2)
    summary["mean_grade"] = (sum(summary[g] * w for g, w in weights.items()) / summary["students"]).round(2)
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

tab1, tab2 = st.tabs(["Side-by-Side Course Comparator", "All-KGP Elective & Course Leaderboard"])

with tab1:
    c1, c2 = st.columns(2)
    course_list = sorted(data["label"].tolist())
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
        st.bar_chart(pd.Series([row1[g] for g in ["EX", "A", "B", "C", "D", "P", "F"]], index=["EX", "A", "B", "C", "D", "P", "F"]))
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
        st.bar_chart(pd.Series([row2[g] for g in ["EX", "A", "B", "C", "D", "P", "F"]], index=["EX", "A", "B", "C", "D", "P", "F"]))
        st.link_button("Open Past Question Papers (IQPS)", row2["iqps_url"])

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
