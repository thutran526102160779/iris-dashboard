"""Dashboard Iris dùng các mô hình và kết quả đã kiểm tra từ notebook."""
from pathlib import Path
import base64
import html
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(page_title="Dashboard Iris", page_icon="🌿", layout="wide")
BASE = Path(__file__).resolve().parent
LABELS = {
    "sepal-length": "Chiều dài đài hoa (cm)", "sepal-width": "Chiều rộng đài hoa (cm)",
    "petal-length": "Chiều dài cánh hoa (cm)", "petal-width": "Chiều rộng cánh hoa (cm)",
}
SPECIES_COLORS = {"Iris-setosa": "#38735d", "Iris-versicolor": "#bc9459", "Iris-virginica": "#9277ad"}
MODEL_COLORS = {
    "KNN": "#4c91c3", "SVM": "#e39846", "Decision Tree": "#8b73bc",
    "Gaussian Naive Bayes": "#ce7585", "Logistic Regression": "#63a679",
    "LDA": "#168b83", "MLPClassifier": "#9a896b",
}
CV_NAMES = {"LR": "Logistic Regression", "LDA": "LDA", "KNN": "KNN", "DT": "Decision Tree", "NB": "Gaussian Naive Bayes", "SVM": "SVM"}

# Chỉ đọc các mô hình đã lưu; không huấn luyện lại trong dashboard.
@st.cache_resource
def read_models():
    return joblib.load(BASE / "iris_models.joblib")

@st.cache_data
def read_table(name):
    return pd.read_csv(BASE / name)

def plot(fig):
    fig.update_layout(template="plotly_white", font=dict(family="Arial, sans-serif", size=13, color="#344a3d"),
                      paper_bgcolor="#fffdf8", plot_bgcolor="#fffdf8",
                      margin=dict(l=15, r=20, t=45, b=25), legend_title_text="")
    fig.update_xaxes(gridcolor="#e9e7de", zerolinecolor="#e9e7de")
    fig.update_yaxes(gridcolor="#e9e7de", zerolinecolor="#e9e7de")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False})

def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")

def score_boxes(frame, chosen, title, original_accuracy=None):
    chosen = [name for name in chosen if name in frame.columns]
    if not chosen:
        st.info("Nhóm đang chọn chưa có điểm CV. Bảng CV gồm sáu mô hình, chưa gồm MLP.")
        return
    values = frame[chosen]
    long = values.melt(var_name="Mô hình", value_name="Accuracy")
    fig = px.box(long, x="Mô hình", y="Accuracy", color="Mô hình",
                 color_discrete_map=MODEL_COLORS, category_orders={"Mô hình": chosen},
                 points="all" if original_accuracy is None else "outliers", title=title)
    fig.update_traces(jitter=0.25, pointpos=0, marker_size=4)
    means = values.mean()
    fig.add_trace(go.Scatter(x=chosen, y=means[chosen], mode="markers", name="Trung bình",
        marker=dict(symbol="diamond", size=10, color="white", line=dict(color="#24384a", width=1.5)),
        hovertemplate="%{x}<br>Trung bình: %{y:.2%}<extra></extra>"))
    for name in chosen:
        value = means[name] if original_accuracy is None else original_accuracy[name] / 100
        fig.add_annotation(x=name, y=1.025, text=f"{value:.2%}", showarrow=False, font=dict(color="#2563eb", size=12))
    fig.update_layout(showlegend=False, height=440)
    fig.update_yaxes(tickformat=".0%", range=[max(0, float(values.min().min()) - 0.04), 1.08])
    fig.update_xaxes(tickangle=-20)
    plot(fig)

# Đường dẫn dựa vào vị trí app.py nên không phụ thuộc thư mục chạy trên Cloud.
try:
    bundle = read_models()
    features = list(bundle["feature_names"])
    encoder = bundle["class_encoder"]
    species_names = list(encoder.classes_)
    raw = read_table("iris_raw.csv")
    clean = read_table("iris_clean.csv")
    comparison = read_table("model_comparison.csv")
    cv = read_table("cv_scores.csv").rename(columns=CV_NAMES)
    bootstrap = read_table("bootstrap_scores.csv")
    predictions = read_table("test_predictions.csv")
    elbow = read_table("elbow.csv")
    tsne = read_table("tsne_clusters.csv")
except (FileNotFoundError, KeyError, ValueError) as exc:
    st.error("Chưa đọc đủ tệp của dashboard. Kiểm tra các tệp đã tải lên kho GitHub.")
    st.code(str(exc))
    st.stop()

model_order = comparison["Mô hình"].tolist()
accuracy_lookup = comparison.set_index("Mô hình")["Accuracy (%)"].to_dict()

# Giao diện thực vật học: ảnh được đọc từ cùng thư mục với app.py.
@st.cache_data
def flower_image():
    path = BASE / "iris_hero.png"
    return base64.b64encode(path.read_bytes()).decode() if path.exists() else ""

st.markdown("""
<style>
:root {--forest:#234e3d;--ink:#263f32;--cream:#f6f4ec;--muted:#758074;--line:#e3e2d7;--violet:#806099;}
[data-testid="stAppViewContainer"]{background:var(--cream);color:var(--ink);font-family:Arial,"Helvetica Neue",sans-serif}
[data-testid="stHeader"]{background:rgba(246,244,236,.96)}
.block-container{max-width:1360px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3,h4,h5,h6{color:var(--ink)!important;font-family:Arial,"Helvetica Neue",sans-serif!important;font-style:normal!important;letter-spacing:0!important;word-spacing:normal!important;font-kerning:normal;text-rendering:auto}
h2,h3{font-family:Arial,"Helvetica Neue",sans-serif!important;font-weight:600!important;line-height:1.35!important}
.iris-brand{display:flex;align-items:center;justify-content:space-between;padding:0 0 22px;border-bottom:1px solid var(--line);margin-bottom:22px}
.iris-wordmark{font:600 29px Georgia,serif;letter-spacing:.12em;color:var(--forest)}
.iris-wordmark span{font:11px Arial,sans-serif;letter-spacing:.16em;margin-left:16px;color:var(--muted)}
.iris-edition{font:11px Arial,sans-serif;letter-spacing:.1em;color:var(--muted)}
.iris-hero{display:grid;grid-template-columns:1.05fr 1fr;min-height:360px;border:1px solid var(--line);border-radius:24px;overflow:hidden;background:#efeee4;margin:20px 0 24px}
.iris-hero-copy{padding:39px 40px;align-self:center}
.iris-eyebrow{font:600 10px Arial,sans-serif;letter-spacing:.2em;color:#73836b;margin-bottom:19px;text-transform:uppercase}
.iris-hero h1{font:600 clamp(30px,3.2vw,46px)/1.28 Arial,"Helvetica Neue",sans-serif!important;letter-spacing:0!important;word-spacing:normal;margin:0 0 19px;color:#294e3b!important}
.iris-hero h1 .iris-accent{font:inherit!important;font-style:normal!important;color:#8866a1;letter-spacing:0!important}
.iris-hero-copy p{font:14px/1.8 Arial,sans-serif;color:#647260;max-width:410px;margin:0 0 20px}
.iris-tags{display:flex;flex-wrap:wrap;gap:8px}
.iris-tags span{font:11px Arial,sans-serif;padding:7px 11px;border:1px solid #d7ddca;border-radius:24px;color:#435d45;background:#f8f7ef}
.iris-hero-photo{min-height:340px;position:relative;background:#ede6d8}
.iris-hero-photo img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:66% center}
.iris-hero-photo small{position:absolute;right:12px;bottom:10px;background:#ffffffb8;padding:3px 7px;border-radius:8px;color:#63705f;font-size:9px}
[data-testid="stMetric"]{background:#fffdf8;border:1px solid var(--line);border-radius:17px;padding:17px 20px;box-shadow:0 4px 20px #354b3017}
[data-testid="stMetricValue"]{color:var(--forest);font-family:Georgia,serif;font-weight:400;font-size:35px}
[data-testid="stMetricLabel"] p{font-size:12px;color:#758074}
.stTabs [data-baseweb="tab-list"]{gap:6px;background:#eaece2;border-radius:14px;padding:6px;margin:18px 0 8px}
.stTabs [data-baseweb="tab"]{height:43px;padding:0 20px;border-radius:10px;color:#647160;font-size:13px}
.stTabs [aria-selected="true"]{background:#254e3c!important;color:#fff!important;box-shadow:0 3px 8px #243e2920}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
[data-testid="stPlotlyChart"]{background:#fffdf8;border:1px solid var(--line);border-radius:18px;padding:8px;overflow:hidden}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:#fffdf8;margin:12px 0}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden}
[data-testid="stForm"]{background:#fffdf8;border:1px solid var(--line);border-radius:19px;padding:24px}
button[kind="primary"], [data-testid="stFormSubmitButton"] button{background:#254e3c!important;color:white!important;border:0!important;border-radius:10px!important;padding:10px 22px!important}
[data-baseweb="select"]>div{background:#fffdf8;border-color:#d7ddcf;border-radius:10px}
[data-testid="stNumberInput"] input{background:#fffdf8;color:#254e3c}
[data-testid="stCaptionContainer"]{color:#7a8274}
.iris-species-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:20px 0 26px}
.iris-species{padding:19px 21px;border:1px solid var(--line);border-radius:17px;background:#fffdf8;position:relative;overflow:hidden}
.iris-species:before{content:"";position:absolute;width:74px;height:74px;border-radius:50%;background:var(--tint);right:-13px;top:-16px;opacity:.55}
.iris-species small{font-size:10px;text-transform:uppercase;letter-spacing:.15em;color:#8b9282}
.iris-species h3{font:600 21px/1.3 Arial,"Helvetica Neue",sans-serif!important;letter-spacing:0!important;margin:9px 0 10px!important;color:var(--accent)!important}
.iris-species p{font-size:12px;color:#7c8478;margin:0}.iris-species b{font-size:22px;color:var(--accent);font-weight:500;margin-right:5px}
.iris-insight{background:#e8eddf;border-left:3px solid #628569;border-radius:0 12px 12px 0;padding:15px 19px;margin:15px 0 23px;font-size:13px;line-height:1.75;color:#526449}
.iris-result{display:flex;align-items:center;gap:23px;background:#e8eddf;border:1px solid #d6dfca;border-radius:20px;padding:25px;margin:20px 0}
.iris-result img{width:105px;height:105px;border-radius:15px;object-fit:cover;object-position:80% center}
.iris-result small{font-size:10px;letter-spacing:.15em;color:#6d8263}.iris-result h2{font:600 30px/1.3 Arial,"Helvetica Neue",sans-serif!important;letter-spacing:0!important;margin:7px 0!important;color:#2a533c!important}
.iris-result p{font-size:12px;color:#74806b;margin:0}
.iris-note{font-size:12px;line-height:1.8;color:#788170;border-top:1px solid var(--line);padding-top:18px;margin-top:25px}
@media(max-width:760px){.block-container{padding:1.2rem}.iris-edition,.iris-wordmark span{display:none}.iris-hero{grid-template-columns:1fr}.iris-hero-copy{padding:26px}.iris-hero-photo{min-height:230px}.iris-species-grid{gap:8px}.iris-species{padding:15px 11px}.iris-species h3{font-size:18px!important}.stTabs [data-baseweb="tab"]{padding:0 10px}.iris-result{padding:16px;gap:14px}.iris-result img{width:75px;height:90px}}
</style>
<div class="iris-brand"><div class="iris-wordmark">❋ IRIS<span>BOTANICAL DATA EXPLORER</span></div><div class="iris-edition">THỰC HÀNH MÁY HỌC · UCI IRIS</div></div>
""", unsafe_allow_html=True)

hero = flower_image()
tab_data, tab_compare, tab_predict, tab_cluster = st.tabs(["Khám phá dữ liệu", "So sánh mô hình", "Dự đoán loài hoa", "Phân cụm"])

def section_intro(kicker, title, text):
    st.markdown(f'<div class="iris-eyebrow">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.subheader(title)
    st.caption(text)

# 1. Khám phá dữ liệu gốc và dữ liệu đã làm sạch.
with tab_data:
    if hero:
        st.markdown(f"""<section class="iris-hero"><div class="iris-hero-copy"><div class="iris-eyebrow">TỪ DỮ LIỆU ĐẾN KHÁM PHÁ</div><h1>Một bông hoa.<br><span class="iris-accent">Nhiều điều để hiểu.</span></h1><p>Khám phá ba loài Iris qua bốn số đo. Theo dõi cách dữ liệu được làm sạch, so sánh mô hình và thử dự đoán của riêng bạn.</p><div class="iris-tags"><span>03 loài hoa</span><span>04 số đo</span><span>07 mô hình</span></div></div><div class="iris-hero-photo"><img src="data:image/png;base64,{hero}" alt="Hình minh họa hoa Iris tím"><small>Ảnh hoa minh họa tạo bằng AI</small></div></section>""", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mẫu ban đầu", len(raw))
    c2.metric("Sau làm sạch", len(clean))
    c3.metric("Mẫu huấn luyện", bundle["n_train"])
    c4.metric("Mẫu kiểm tra", bundle["n_test"])
    st.caption("150 → 147 mẫu sau khi loại ba dòng trùng · Chia huấn luyện/kiểm tra 80/20: 117/30 mẫu.")
    counts_clean = clean["class"].value_counts()
    cards = []
    for i, name in enumerate(species_names):
        color = SPECIES_COLORS[name]
        cards.append(f'<article class="iris-species" style="--accent:{color};--tint:{color}30"><small>LOÀI 0{i+1}</small><h3>{html.escape(name.removeprefix("Iris-"))}</h3><p><b>{int(counts_clean.get(i, 0))}</b> mẫu sau làm sạch</p></article>')
    st.markdown('<div class="iris-species-grid">' + ''.join(cards) + '</div>', unsafe_allow_html=True)
    st.subheader("Nhìn gần hơn vào dữ liệu")
    source = st.radio("Chọn dữ liệu để xem", ["Ban đầu", "Sau làm sạch"], index=1, horizontal=True, key="data_source")
    view = (raw if source == "Ban đầu" else clean).copy()
    view["Loài hoa"] = encoder.inverse_transform(view["class"].to_numpy(dtype=int))
    selected_species = st.multiselect("Loài hoa hiển thị", species_names, default=species_names, key="species_filter")
    filtered = view[view["Loài hoa"].isin(selected_species)].copy()
    st.caption(f"Đang xem {len(filtered)}/{len(view)} mẫu. Các số đo sử dụng đơn vị cm.")
    if filtered.empty:
        st.info("Chọn ít nhất một loài để xem bảng và biểu đồ.")
    else:
        with st.expander("Xem bảng dữ liệu đang chọn"):
            st.dataframe(filtered[features + ["Loài hoa"]].rename(columns=LABELS), hide_index=True, width="stretch")
        with st.expander("Số lượng từng loài và phân bố số đo"):
            left, right = st.columns(2)
            with left:
                counts = filtered["Loài hoa"].value_counts().rename_axis("Loài hoa").reset_index(name="Số mẫu")
                fig = px.bar(counts, x="Loài hoa", y="Số mẫu", color="Loài hoa", text="Số mẫu", color_discrete_map=SPECIES_COLORS, title="Số mẫu của từng loài")
                fig.update_layout(showlegend=False)
                plot(fig)
            with right:
                feature = st.selectbox("Số đo trên histogram", features, format_func=LABELS.get, key="hist_feature")
                bins = st.slider("Số khoảng histogram", 5, 30, 10, key="hist_bins")
                fig = px.histogram(filtered, x=feature, color="Loài hoa", nbins=bins, opacity=0.65, barmode="overlay", color_discrete_map=SPECIES_COLORS, labels=LABELS, title="Phân bố số đo")
                fig.update_yaxes(title="Số mẫu")
                plot(fig)
        a, b = st.columns(2)
        xf = a.selectbox("Số đo trên trục ngang", features, index=2, format_func=LABELS.get, key="scatter_x")
        yf = b.selectbox("Số đo trên trục dọc", features, index=3, format_func=LABELS.get, key="scatter_y")
        fig = px.scatter(filtered, x=xf, y=yf, color="Loài hoa", hover_data=features, color_discrete_map=SPECIES_COLORS, labels=LABELS, title="Mối liên hệ giữa hai số đo")
        fig.update_traces(marker=dict(size=9, line=dict(width=0.6, color="white")))
        plot(fig)
        with st.expander("Thống kê mô tả và tương quan Pearson"):
            st.dataframe(filtered[features].describe().T.rename(index=LABELS).round(3), width="stretch")
            if len(filtered) > 1:
                corr = filtered[features].corr()
                fig = px.imshow(corr, x=[LABELS[c] for c in features], y=[LABELS[c] for c in features],
                    zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".3f", aspect="auto", labels=dict(color="Pearson r"))
                fig.update_xaxes(side="bottom")
                plot(fig)
        st.download_button("Tải bảng đang xem", csv_bytes(filtered[features + ["Loài hoa"]]), file_name="iris_filtered.csv", mime="text/csv", key="download_data")

# 2. So sánh chỉ số, ma trận nhầm lẫn, CV, bootstrap và từng mẫu kiểm tra.
with tab_compare:
    section_intro("02 / ĐÁNH GIÁ MÔ HÌNH", "Bảy cách học từ một bộ dữ liệu", "So sánh công bằng trên cùng tập kiểm tra, với ba loài được đánh giá riêng.")
    a, b, c = st.columns(3)
    best_test = comparison.sort_values("Accuracy (%)", ascending=False).iloc[0]
    best_cv = cv.mean().idxmax()
    a.metric(f"Accuracy kiểm tra cao nhất · {best_test['Mô hình']}", f"{best_test['Accuracy (%)']:.2f}%")
    b.metric(f"CV trung bình cao nhất · {best_cv}", f"{cv[best_cv].mean():.2%}")
    c.metric("Mẫu kiểm tra độc lập", bundle["n_test"])
    st.markdown('<div class="iris-insight">Kết quả tốt nhất trên lần chia hiện tại: LDA đúng 30/30 mẫu. Kết quả này chưa bảo đảm dự đoán đúng mọi mẫu mới.</div>', unsafe_allow_html=True)
    st.caption("CV dùng 117 mẫu huấn luyện. Các chỉ số kiểm tra được tính từ 30 mẫu giữ riêng; không dùng chúng để huấn luyện.")
    selected_models = st.multiselect("Mô hình hiển thị", model_order, default=model_order, key="model_filter")
    chosen_table = comparison[comparison["Mô hình"].isin(selected_models)].copy()
    if chosen_table.empty:
        st.info("Chọn ít nhất một mô hình để xem kết quả.")
    else:
        with st.expander("Bảng đầy đủ: Accuracy, Precision, Recall và F1 macro"):
            st.dataframe(chosen_table, hide_index=True, width="stretch")
        chart_table = chosen_table.sort_values("Accuracy (%)", kind="stable")
        fig = px.bar(chart_table, x="Accuracy (%)", y="Mô hình", orientation="h", text="Accuracy (%)", title="Accuracy trên 30 mẫu kiểm tra")
        fig.update_traces(texttemplate="%{x:.2f}%", textposition="outside", marker_color=["#168b83" if v == chart_table["Accuracy (%)"].max() else "#8da9c0" for v in chart_table["Accuracy (%)"]])
        fig.update_layout(xaxis_range=[0, 108], height=420)
        plot(fig)
        st.caption("Macro là trung bình chỉ số của ba loài với trọng số bằng nhau. Kết quả mô tả lần chia dữ liệu hiện tại.")
        cm_model = st.selectbox("Mô hình xem ma trận nhầm lẫn", selected_models, key="confusion_model")
        normalized = st.checkbox("Hiển thị tỷ lệ theo loài thực tế", value=True, key="normalized_cm")
        truth = predictions["Nhãn thực tế"].to_numpy(dtype=int)
        predicted = predictions[cm_model].to_numpy(dtype=int)
        cm = confusion_matrix(truth, predicted, labels=np.arange(len(species_names)), normalize="true" if normalized else None)
        fig = px.imshow(cm, x=species_names, y=species_names, zmin=0, zmax=1 if normalized else max(1, int(cm.max())),
            color_continuous_scale="Blues", text_auto=".1%" if normalized else True, aspect="auto",
            labels=dict(x="Loài dự đoán", y="Loài thực tế", color="Tỷ lệ" if normalized else "Số mẫu"), title=f"Ma trận nhầm lẫn: {cm_model}")
        fig.update_xaxes(side="bottom")
        plot(fig)
        st.caption("Hàng: loài thực tế; cột: loài dự đoán. Khi chuẩn hóa theo hàng, đường chéo là recall của từng loài.")
        with st.expander("Báo cáo phân loại và các mẫu kiểm tra"):
            report = classification_report(truth, predicted, labels=np.arange(len(species_names)), target_names=species_names, output_dict=True, zero_division=0)
            report_table = pd.DataFrame({name: values for name, values in report.items() if isinstance(values, dict)}).T
            st.caption(f"Accuracy của {cm_model} trên 30 mẫu kiểm tra: {accuracy_lookup[cm_model]:.2f}%")
            st.dataframe(report_table.round(4), width="stretch")
            wrong_only = st.checkbox("Chỉ hiện mẫu dự đoán sai", key="wrong_only")
            details = predictions[["Mẫu kiểm tra"] + features].copy()
            details["Loài thực tế"] = encoder.inverse_transform(truth)
            details["Loài dự đoán"] = encoder.inverse_transform(predicted)
            details["Đúng"] = truth == predicted
            if wrong_only:
                details = details[~details["Đúng"]]
            st.dataframe(details.rename(columns=LABELS), hide_index=True, width="stretch")
        with st.expander("Độ ổn định qua 10-fold cross-validation"):
            score_boxes(cv, selected_models, "Accuracy qua 10 fold trên 117 mẫu")
            st.caption("Chấm: từng fold; hình thoi trắng và nhãn xanh: trung bình CV. MLP được đánh giá bổ sung trên tập kiểm tra, chưa thuộc sáu mô hình CV.")
        with st.expander("Bootstrap accuracy · 1.000 lần lấy mẫu lại"):
            score_boxes(bootstrap, selected_models, "1.000 lần lấy mẫu lại từ 30 mẫu kiểm tra", accuracy_lookup)
            st.caption("Các mô hình được huấn luyện một lần. Hình thoi: trung bình bootstrap; nhãn xanh: accuracy kiểm tra ban đầu.")
        with st.expander("Quan sát từng mẫu dự đoán đúng và sai"):
            correct = np.array([predictions[name].to_numpy() == truth for name in selected_models])
            row_labels = [f"{name} ({int(row.sum())}/30)" for name, row in zip(selected_models, correct)]
            pn = np.array([encoder.inverse_transform(predictions[name].to_numpy(dtype=int)) for name in selected_models])
            tn = np.tile(encoder.inverse_transform(truth), (len(selected_models), 1))
            fig = go.Figure(go.Heatmap(z=correct.astype(int), x=predictions["Mẫu kiểm tra"], y=row_labels,
                zmin=0, zmax=1, colorscale=[[0, "#f1c2a8"], [1, "#16615a"]], showscale=False, xgap=1, ygap=1,
                text=np.where(correct, "Đúng", "Sai"), customdata=np.stack([tn, pn], axis=-1),
                hovertemplate="Mẫu %{x}<br>%{y}<br>Thực tế: %{customdata[0]}<br>Dự đoán: %{customdata[1]}<br>%{text}<extra></extra>"))
            wr, wc = np.where(~correct)
            fig.add_trace(go.Scatter(x=wc + 1, y=[row_labels[i] for i in wr], mode="markers", marker=dict(symbol="x", size=8, color="#7b2c17"), showlegend=False, hoverinfo="skip"))
            fig.update_layout(height=max(260, len(selected_models) * 40 + 100), xaxis_title="Thứ tự mẫu kiểm tra")
            fig.update_yaxes(autorange="reversed")
            plot(fig)
            st.caption("Xanh: đúng; cam có dấu ×: sai. Thứ tự mẫu bắt đầu từ 1 trong tập kiểm tra hiện tại.")
        st.download_button("Tải bảng so sánh", csv_bytes(chosen_table), file_name="iris_model_comparison.csv", mime="text/csv", key="download_comparison")

# 3. Dự đoán từ số đo mới bằng các mô hình đã lưu.
with tab_predict:
    section_intro("03 / THỬ DỰ ĐOÁN", "Bông hoa của bạn thuộc loài nào?", "Nhập bốn số đo bằng cm, chọn mô hình và khám phá kết quả.")
    st.caption("Sử dụng số đo gốc theo cm, đúng thứ tự đầu vào đã huấn luyện.")
    with st.form("iris_prediction_form"):
        selected_model = st.selectbox("Mô hình phân loại", model_order, key="prediction_model")
        columns = st.columns(4)
        inputs = [column.number_input(LABELS[f], min_value=0.01, value=float(clean[f].median()), step=0.1, format="%.2f", key=f"predict_{f}") for column, f in zip(columns, features)]
        submitted = st.form_submit_button("Dự đoán loài hoa", type="primary")
    if submitted:
        x = np.array(inputs, dtype=float).reshape(1, -1)
        if not np.isfinite(x).all() or (x <= 0).any():
            st.error("Bốn số đo cần là các số hữu hạn lớn hơn 0.")
        else:
            model = bundle["models"][selected_model]
            code = int(model.predict(x)[0])
            result = {
                "model": selected_model, "inputs": inputs, "species": encoder.inverse_transform([code])[0],
                "outside": [LABELS[f] for f, v in zip(features, inputs) if v < clean[f].min() or v > clean[f].max()],
                "all_models": [{"Mô hình": name, "Loài dự đoán": encoder.inverse_transform(item.predict(x).astype(int))[0]} for name, item in bundle["models"].items()],
                "probabilities": None,
            }
            if hasattr(model, "predict_proba"):
                result["probabilities"] = pd.DataFrame({"Loài hoa": encoder.inverse_transform(model.classes_.astype(int)), "Xác suất ước lượng": model.predict_proba(x)[0]})
            st.session_state["prediction_result"] = result
    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        thumb = f'<img src="data:image/png;base64,{hero}" alt="Hoa Iris minh họa">' if hero else ''
        st.markdown(f'<div class="iris-result">{thumb}<div><small>KẾT QUẢ DỰ ĐOÁN</small><h2>{html.escape(result["species"])}</h2><p>Mô hình {html.escape(result["model"])} · Kết quả cho các số đo trong bảng dưới</p></div></div>', unsafe_allow_html=True)
        st.caption(f"Mô hình: {result['model']} · Accuracy trên 30 mẫu kiểm tra: {accuracy_lookup[result['model']]:.2f}%")
        st.dataframe(pd.DataFrame([dict(zip(features, result["inputs"]))]).rename(columns=LABELS), hide_index=True, width="stretch")
        if result["outside"]:
            st.warning("Số đo nằm ngoài khoảng quan sát của dữ liệu thực hành: " + ", ".join(result["outside"]) + ".")
        if result["probabilities"] is not None:
            fig = px.bar(result["probabilities"], x="Loài hoa", y="Xác suất ước lượng", color="Loài hoa", color_discrete_map=SPECIES_COLORS, text_auto=".1%", title="Xác suất do mô hình ước lượng")
            fig.update_layout(showlegend=False)
            fig.update_yaxes(range=[0, 1.08], tickformat=".0%")
            plot(fig)
        else:
            st.caption("SVM trong bài thực hành cung cấp nhãn dự đoán, không có bảng xác suất đã hiệu chỉnh.")
        with st.expander("Đối chiếu dự đoán của bảy mô hình cho cùng số đo"):
            st.dataframe(pd.DataFrame(result["all_models"]), hide_index=True, width="stretch")

# 4. Phân cụm khám phá: Elbow, t-SNE và đối chiếu với loài thực tế.
with tab_cluster:
    section_intro("04 / KHÁM PHÁ PHÂN CỤM", "Khi dữ liệu tự tìm nhóm", "K-Means phân nhóm 147 mẫu theo bốn số đo. t-SNE giúp quan sát cấu trúc trên mặt phẳng.")
    st.caption("K-Means dùng bốn số đo, không dùng nhãn loài. Các số cụm 1–4 không phải mã của ba loài hoa.")
    kmeans = bundle["kmeans"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Mẫu phân cụm", len(clean))
    c2.metric("Số cụm thực nghiệm", kmeans.n_clusters)
    c3.metric("WCSS", f"{kmeans.inertia_:.4f}")
    fig = px.line(elbow, x="Số cụm k", y="WCSS", markers=True, title="Elbow: khảo sát k từ 1 đến 7")
    fig.add_vline(x=kmeans.n_clusters, line_dash="dash", line_color="#168b83")
    fig.update_xaxes(dtick=1)
    plot(fig)
    st.caption("k=4 là cấu hình thực nghiệm của bài. Elbow hỗ trợ cân nhắc số cụm, không tự khẳng định bốn cụm là tối ưu.")
    cluster_view = tsne.copy()
    cluster_view["Cụm"] = cluster_view["Cluster"].astype(str)
    cluster_view["Loài thực tế"] = encoder.inverse_transform(clean["class"].to_numpy(dtype=int))
    for f in features:
        cluster_view[f] = clean[f].to_numpy()
    color_by = st.radio("Tô màu hình t-SNE theo", ["Cụm K-Means", "Loài thực tế"], horizontal=True, key="cluster_color")
    color_column = "Cụm" if color_by == "Cụm K-Means" else "Loài thực tế"
    colors = {"1": "#6e9fb5", "2": "#52886c", "3": "#bc9459", "4": "#9277ad"} if color_column == "Cụm" else SPECIES_COLORS
    fig = px.scatter(cluster_view, x="t-SNE 1", y="t-SNE 2", color=color_column, color_discrete_map=colors,
                     hover_data=features + ["Cụm", "Loài thực tế"], labels=LABELS, title="t-SNE: biểu diễn dữ liệu trên mặt phẳng")
    fig.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=0.7, color="white")))
    plot(fig)
    st.caption("Nhãn cụm được tính trong không gian bốn số đo. Tọa độ t-SNE chỉ phục vụ hiển thị, không có đơn vị cm.")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Số mẫu trong từng cụm")
        st.dataframe(cluster_view.groupby("Cụm").size().reset_index(name="Số mẫu"), hide_index=True, width="stretch")
    with right:
        st.markdown("#### Đối chiếu cụm và loài thực tế")
        st.dataframe(pd.crosstab(cluster_view["Cụm"], cluster_view["Loài thực tế"]), width="stretch")
    with st.expander("Tâm cụm theo bốn số đo gốc"):
        centers = pd.DataFrame(kmeans.cluster_centers_, columns=features)
        centers.insert(0, "Cụm", np.arange(1, kmeans.n_clusters + 1))
        st.dataframe(centers.rename(columns=LABELS).round(3), hide_index=True, width="stretch")
    st.download_button("Tải bảng tọa độ và nhãn cụm", csv_bytes(cluster_view), file_name="iris_tsne_clusters_147.csv", mime="text/csv", key="download_clusters")
st.divider()
st.caption("Nguồn: bộ dữ liệu Iris từ UCI và kết quả thực hành đã lưu. Các mô hình được dùng lại, không huấn luyện lại khi mở dashboard.")
