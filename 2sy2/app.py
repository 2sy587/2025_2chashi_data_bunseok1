#import streamlit as st

# st.write('  ')
#st.write('내 학번은 20812')
#st.write('mafumafu is god')
#st.write('mafumafu is Love')
#st.write('hkt ntm mk ri rt is nesekki ')

# app.py
import os
import io
import pandas as pd
import numpy as np
import altair as alt
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Software Defect Dataset Explorer", layout="wide")

# -----------------------
# Sidebar: Data loading
# -----------------------
st.sidebar.header("데이터 불러오기")
default_path = "/mnt/data/software_defects_multilang_ast_1000.csv"
use_default = st.sidebar.checkbox("기본 경로 사용 (/mnt/data/...)", value=True)
uploaded = None
if use_default and os.path.exists(default_path):
    uploaded = io.BytesIO(open(default_path, "rb").read())
else:
    uploaded = st.sidebar.file_uploader("CSV 파일 업로드", type=["csv"])

@st.cache_data
def load_data(file_like):
    df = pd.read_csv(file_like)
    return df

data = None
if uploaded is not None:
    data = load_data(uploaded)

st.title("🧪 Software Defects (Multilang) — 시각 분석 & 간단 모델")
st.caption("다국어 함수 코드의 정적 분석 지표로 결함(defect)을 탐색하고 분류 모델을 시도합니다.")

if data is None:
    st.info("좌측에서 CSV 파일을 업로드하거나 기본 경로를 사용하세요.")
    st.stop()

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

# Ensure types
numeric_cols = [
    "lines_of_code","cyclomatic_complexity","token_count",
    "num_ifs","num_returns","num_func_calls","ast_nodes","defect"
]
for c in numeric_cols:
    data[c] = pd.to_numeric(data[c], errors="coerce")
data = data.dropna(subset=numeric_cols).copy()
data["defect"] = data["defect"].astype(int)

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
# Filters
# -----------------------
st.sidebar.header("필터")
langs = sorted(data["language"].unique().tolist())
sel_langs = st.sidebar.multiselect("언어 선택", langs, default=langs)
loc_max = int(data["lines_of_code"].max())
loc_range = st.sidebar.slider("라인 수(LOC) 범위", 0, loc_max, (0, loc_max))
show_code = st.sidebar.checkbox("표 미리보기에 code 컬럼 포함", value=False)

df = data.query("language in @sel_langs").copy()
df = df[(df["lines_of_code"] >= loc_range[0]) & (df["lines_of_code"] <= loc_range[1])]

st.subheader("📄 데이터 미리보기")
preview_cols = [c for c in df.columns if c != "code"] if not show_code else df.columns
st.dataframe(df[preview_cols].head(50), use_container_width=True)

# -----------------------
# Distributions
# -----------------------
st.subheader("📊 분포 & 카운트")

left, right = st.columns(2)
with left:
    st.markdown("**언어별 샘플 수**")
    lang_count = df["language"].value_counts().reset_index()
    lang_count.columns = ["language", "count"]
    chart1 = alt.Chart(lang_count).mark_bar().encode(
        x=alt.X("language:N", sort="-y"),
        y="count:Q",
        tooltip=["language", "count"]
    )
    st.altair_chart(chart1, use_container_width=True)

with right:
    st.markdown("**결함(1) / 정상(0) 비율**")
    cls_count = df["defect"].value_counts().sort_index().rename_axis("defect").reset_index(name="count")
    cls_count["label"] = cls_count["defect"].map({0: "정상(0)", 1: "결함(1)"})
    chart2 = alt.Chart(cls_count).mark_arc(innerRadius=40).encode(
        theta="count:Q",
        color=alt.Color("label:N", legend=None),
        tooltip=["label", "count"]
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

# Histogram (Altair)
hist = alt.Chart(df).mark_bar(opacity=0.8).encode(
    x=alt.X(f"{feat}:Q", bin=alt.Bin(maxbins=30)),
    y="count()",
    tooltip=[feat, alt.Tooltip("count()", title="count")]
)
st.altair_chart(hist, use_container_width=True)

# Boxplot by language
box = alt.Chart(df).mark_boxplot().encode(
    x="language:N",
    y=alt.Y(f"{feat}:Q"),
    tooltip=["language", feat]
)
st.altair_chart(box, use_container_width=True)

st.markdown("---")

# -----------------------
# Correlation Heatmap
# -----------------------
st.subheader("🧪 상관관계 히트맵")
corr = df[feature_cols + ["defect"]].corr(numeric_only=True)
corr_df = corr.reset_index().melt("index")
corr_df.columns = ["feature_x", "feature_y", "corr"]
heat = alt.Chart(corr_df).mark_rect().encode(
    x=alt.X("feature_x:N", sort=feature_cols + ["defect"]),
    y=alt.Y("feature_y:N", sort=feature_cols + ["defect"]),
    color=alt.Color("corr:Q", scale=alt.Scale(scheme="redyellowblue")),
    tooltip=["feature_x", "feature_y", alt.Tooltip("corr:Q", format=".2f")]
).properties(height=360)
st.altair_chart(heat, use_container_width=True)

st.markdown("---")

# -----------------------
# Simple Modeling
# -----------------------
st.subheader("🤖 결함 예측 (Quick Baselines)")
st.caption("간단한 분류기(로지스틱/랜덤포레스트)를 학습해 참조용 성능을 보여줍니다.")

# Features + target
X = df[feature_cols].copy()
y = df["defect"].copy()

# Train/Test split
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
    clf = LogisticRegression(max_iter=200, n_jobs=None)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    y_proba = getattr(clf, "predict_proba")(X_test_s)[:, 1] if hasattr(clf, "predict_proba") else None
else:
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=random_state,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = getattr(clf, "predict_proba")(X_test)[:, 1] if hasattr(clf, "predict_proba") else None

# Metrics
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
acc = report["accuracy"]
precision = report["1"]["precision"] if "1" in report else 0.0
recall = report["1"]["recall"] if "1" in report else 0.0
f1 = report["1"]["f1-score"] if "1" in report else 0.0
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
        "importance": clf.feature_importances_
    }).sort_values("importance", ascending=False)
    bar = alt.Chart(imp).mark_bar().encode(
        x=alt.X("importance:Q"),
        y=alt.Y("feature:N", sort="-x"),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")]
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
grp = df.groupby("language").agg(
    samples=("defect","size"),
    defect_rate=("defect","mean"),
    avg_loc=("lines_of_code","mean"),
    avg_cc=("cyclomatic_complexity","mean"),
    avg_tokens=("token_count","mean")
).reset_index()
grp["defect_rate"] = (grp["defect_rate"]*100).round(2)
st.dataframe(grp, use_container_width=True)

st.success("분석이 완료되었습니다. 좌측 필터와 옵션을 바꿔가며 탐색해 보세요!")
