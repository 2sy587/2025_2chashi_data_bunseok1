# app.py — auto-load CSV from same folder (no manual upload required)
# -*- coding: utf-8 -*-

import os
import io
import pandas as pd
import numpy as np
import altair as alt
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Software Defect Dataset Explorer", layout="wide")

# -----------------------
# Locate CSV automatically (same folder preferred)
# -----------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "software_defects_multilang_ast_1000.csv"),
    os.path.join(SCRIPT_DIR, "data", "software_defects_multilang_ast_1000.csv"),
    "/mnt/data/software_defects_multilang_ast_1000.csv",
]

def _first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None

CSV_PATH = _first_existing(CSV_CANDIDATES)

st.title("🧪 Software Defects (Multilang) — 시각 분석 & 간단 모델")

# Small status banner at the top-right
status_col1, status_col2 = st.columns([1, 2])
with status_col2:
    if CSV_PATH:
        st.caption(f"데이터 소스: `{os.path.basename(CSV_PATH)}` (자동 로드)")
    else:
        st.caption("데이터 소스: (없음) — 같은 폴더에 CSV를 두면 자동으로 로드됩니다.")

@st.cache_data(show_spinner=True)
def load_data_from_path(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        buf = io.BytesIO(f.read())
    df = pd.read_csv(buf)
    return df

# -----------------------
# Load data or stop with a helpful message
# -----------------------
if not CSV_PATH:
    st.error(
        "CSV 파일을 찾을 수 없습니다. `app.py`와 같은 폴더에 "
        "`software_defects_multilang_ast_1000.csv`를 두고 다시 실행하세요."
    )
    st.stop()

try:
    data = load_data_from_path(CSV_PATH)
except Exception as e:
    st.exception(e)
    st.stop()

st.caption("다국어 함수 코드의 정적 분석 지표로 결함(defect)을 탐색하고 분류 모델을 시도합니다.")

# -----------------------
# Basic validation
# -----------------------
required_cols = [
    "function_name","code","language","lines_of_code","cyclomatic_complexity",
    "token_count","num_ifs","num_returns","num_func_calls","ast_nodes","defect"
]
missing = [c for c in required_cols if c not in data.columns]
if missing:
    st.error(f"필수 컬럼이 없습니다: {missing}")
    st.stop()

# Ensure numeric types
numeric_cols = [
    "lines_of_code","cyclomatic_complexity","token_count",
    "num_ifs","num_returns","num_func_calls","ast_nodes","defect"
]
for c in numeric_cols:
    data[c] = pd.to_numeric(data[c], errors="coerce")

data = data.dropna(subset=numeric_cols).copy()
if data.empty:
    st.error("모든 행이 누락값으로 제거되어 데이터가 비었습니다. 전처리를 확인하세요.")
    st.stop()

# Ensure integer target
try:
    data["defect"] = data["defect"].astype(int)
except Exception:
    st.error("`defect` 컬럼을 정수형으로 변환할 수 없습니다. 0/1로 구성되어 있는지 확인하세요.")
    st.stop()

# -----------------------
# Top metrics
# -----------------------
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("전체 샘플 수", f"{len(data):,}")
col_b.metric("프로그래밍 언어 수", data["language"].nunique())
col_c.metric("결함 비율(%)", f"{data['defect'].mean()*100:.1f}")
col_d.metric("평균 LOC", f"{data['lines_of_code'].mean():.2f}")

st.markdown("---")

# -----------------------
# Filters (sidebar)
# -----------------------
st.sidebar.header("필터")
langs = sorted(data["language"].unique().tolist())
sel_langs = st.sidebar.multiselect("언어 선택", langs, default=langs)
loc_max = int(data["lines_of_code"].max())
loc_range = st.sidebar.slider("라인 수(LOC) 범위", 0, loc_max, (0, loc_max))
show_code = st.sidebar.checkbox("표 미리보기에 code 컬럼 포함", value=False)

# Apply filters
_df = data.query("language in @sel_langs").copy()
_df = _df[(_df["lines_of_code"] >= loc_range[0]) & (_df["lines_of_code"] <= loc_range[1])]

if _df.empty:
    st.info("현재 필터로는 행이 없습니다. 필터를 조정하세요.")
    st.stop()

st.subheader("📄 데이터 미리보기")
preview_cols = [c for c in _df.columns if c != "code"] if not show_code else _df.columns
st.dataframe(_df[preview_cols].head(50), use_container_width=True)

# -----------------------
# Distributions
# -----------------------
st.subheader("📊 분포 & 카운트")
left, right = st.columns(2)
with left:
    st.markdown("**언어별 샘플 수**")
    lang_count = _df["language"].value_counts().reset_index()
    lang_count.columns = ["language", "count"]
    chart1 = alt.Chart(lang_count).mark_bar().encode(
        x=alt.X("language:N", sort="-y"),
        y="count:Q",
        tooltip=["language", "count"],
    )
    st.altair_chart(chart1, use_container_width=True)

with right:
    st.markdown("**결함(1) / 정상(0) 비율**")
    cls_count = _df["defect"].value_counts().sort_index().rename_axis("defect").reset_index(name="count")
    cls_count["label"] = cls_count["defect"].map({0: "정상(0)", 1: "결함(1)"})
    chart2 = alt.Chart(cls_count).mark_arc(innerRadius=40).encode(
        theta="count:Q",
        color=alt.Color("label:N", legend=None),
        tooltip=["label", "count"],
    )
    st.altair_chart(chart2, use_container_width=True)

st.markdown("---")

# -----------------------
# Feature Explorer
# -----------------------
st.subheader("🧭 특징(Feature) 탐색")
feature_cols = [
    "lines_of_code","cyclomatic_complexity","token_count",
    "num_ifs","num_returns","num_func_calls","ast_nodes"
]
feat = st.selectbox("분포 확인할 수치 컬럼", feature_cols, index=0)

hist = alt.Chart(_df).mark_bar(opacity=0.8).encode(
    x=alt.X(f"{feat}:Q", bin=alt.Bin(maxbins=30)),
    y="count()",
    tooltip=[feat, alt.Tooltip("count()", title="count")],
)
st.altair_chart(hist, use_container_width=True)

box = alt.Chart(_df).mark_boxplot().encode(
    x="language:N",
    y=alt.Y(f"{feat}:Q"),
    tooltip=["language", feat],
)
st.altair_chart(box, use_container_width=True)

st.markdown("---")

# -----------------------
# Correlation Heatmap
# -----------------------
st.subheader("🧪 상관관계 히트맵")
corr = _df[feature_cols + ["defect"]].corr(numeric_only=True)
corr_df = corr.reset_index().melt("index")
corr_df.columns = ["feature_x", "feature_y", "corr"]
heat = alt.Chart(corr_df).mark_rect().encode(
    x=alt.X("feature_x:N", sort=feature_cols + ["defect"]),
    y=alt.Y("feature_y:N", sort=feature_cols + ["defect"]),
    color=alt.Color("corr:Q", scale=alt.Scale(scheme="redyellowblue")),
    tooltip=["feature_x", "feature_y", alt.Tooltip("corr:Q", format=".2f")],
).properties(height=360)
st.altair_chart(heat, use_container_width=True)

st.markdown("---")

# -----------------------
# Simple Modeling
# -----------------------
st.subheader("🤖 결함 예측 (Quick Baselines)")
st.caption("간단한 분류기(로지스틱/랜덤포레스트)를 학습해 참조용 성능을 보여줍니다.")

# Features + target
X = _df[feature_cols].copy()
y = _df["defect"].copy()

# Train/Test split
if y.nunique() < 2:
    st.warning("현재 필터에서 타깃 클래스가 하나뿐입니다. 다른 필터를 선택해 주세요.")
    st.stop()

test_size = st.slider("테스트 세트 비율", 0.1, 0.5, 0.2, 0.05)
random_state = st.number_input("random_state", min_value=0, value=42, step=1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state, stratify=y
)

# Model selection
model_name = st.selectbox("모델 선택", ["LogisticRegression", "RandomForestClassifier"], index=1)

# Train
if model_name == "LogisticRegression":
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    clf = LogisticRegression(max_iter=200)  # removed n_jobs for compatibility
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    y_proba = clf.predict_proba(X_test_s)[:, 1] if hasattr(clf, "predict_proba") else None
else:
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None

# Metrics
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
acc = report.get("accuracy", 0.0)
precision = report.get("1", {}).get("precision", 0.0)
recall = report.get("1", {}).get("recall", 0.0)
f1 = report.get("1", {}).get("f1-score", 0.0)
auc = roc_auc_score(y_test, y_proba) if y_proba is not None else float("nan")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", f"{acc:.3f}")
m2.metric("Precision(Defect=1)", f"{precision:.3f}")
m3.metric("Recall(Defect=1)", f"{recall:.3f}")
m4.metric("F1(Defect=1)", f"{f1:.3f}")
m5.metric("ROC AUC", f"{auc:.3f}" if not np.isnan(auc) else "N/A")

# Confusion matrix table
st.markdown("**Confusion Matrix**")
cm_df = pd.DataFrame(cm, index=["True 0", "True 1"], columns=["Pred 0", "Pred 1"])
st.dataframe(cm_df, use_container_width=True)

# Feature importance (if available)
if hasattr(clf, "feature_importances_"):
    st.markdown("**Feature Importances (RandomForest)**")
    imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False)
    bar = alt.Chart(imp).mark_bar().encode(
        x=alt.X("importance:Q"),
        y=alt.Y("feature:N", sort="-x"),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
    )
    st.altair_chart(bar, use_container_width=True)

# ROC Curve (matplotlib)
if y_proba is not None:
    st.markdown("**ROC Curve**")
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    st.pyplot(fig, clear_figure=True)

st.markdown("---")

# -----------------------
# Per-language breakdown
# -----------------------
st.subheader("🧩 언어별 지표")
grp = _df.groupby("language").agg(
    samples=("defect", "size"),
    defect_rate=("defect", "mean"),
    avg_loc=("lines_of_code", "mean"),
    avg_cc=("cyclomatic_complexity", "mean"),
    avg_tokens=("token_count", "mean"),
).reset_index()
grp["defect_rate"] = (grp["defect_rate"] * 100).round(2)
st.dataframe(grp, use_container_width=True)

st.success("CSV를 자동으로 불러와 분석을 완료했습니다. 좌측 필터와 옵션을 바꿔가며 탐색해 보세요!")
