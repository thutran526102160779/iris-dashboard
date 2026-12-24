"""Dashboard Iris dùng các mô hình và kết quả đã kiểm tra từ notebook."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(page_title="Dashboard Iris", page_icon="🌸", layout="wide")
BASE = Path(__file__).resolve().parent
LABELS = {
    "sepal-length": "Chiều dài đài hoa (cm)", "sepal-width": "Chiều rộng đài hoa (cm)",
    "petal-length": "Chiều dài cánh hoa (cm)", "petal-width": "Chiều rộng cánh hoa (cm)",
}
SPECIES_COLORS = {"Iris-setosa": "#168b83", "Iris-versicolor": "#e39846", "Iris-virginica": "#7762bb"}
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
    fig.update_layout(template="plotly_white", font=dict(family="Arial, sans-serif", size=13),
                      margin=dict(l=15, r=20, t=45, b=25), legend_title_text="")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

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
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f8fafb;}
[data-testid="stMetric"] {background: white; border: 1px solid #e2e9ed; border-radius: 14px; padding: 15px 18px;}
[data-testid="stMetricValue"] {color: #117b75;}
.stTabs [data-baseweb="tab-list"] {gap: 16px;}
</style>
""", unsafe_allow_html=True)
st.title("🌸 Khám phá và dự đoán hoa Iris")
st.caption("Bốn số đo · Ba loài hoa · Bảy mô hình phân loại")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mẫu ban đầu", len(raw))
c2.metric("Mẫu sau làm sạch", len(clean))
c3.metric("Mẫu huấn luyện", bundle["n_train"])
c4.metric("Mẫu kiểm tra", bundle["n_test"])
st.caption("Đã loại ba dòng trùng. Phân loại dùng cùng lần chia 117/30; phân cụm dùng toàn bộ 147 mẫu đã làm sạch.")
tab_data, tab_compare, tab_predict, tab_cluster = st.tabs(["Khám phá dữ liệu", "So sánh mô hình", "Dự đoán loài hoa", "Phân cụm"])

# 1. Khám phá dữ liệu gốc và dữ liệu đã làm sạch.
with tab_data:
    st.subheader("Hiểu dữ liệu trước khi dự đoán")
    source = st.radio("Chọn dữ liệu để xem", ["Ban đầu", "Sau làm sạch"], index=1, horizontal=True, key="data_source")
    view = (raw if source == "Ban đầu" else clean).copy()
    view["Loài hoa"] = encoder.inverse_transform(view["class"].to_numpy(dtype=int))
    selected_species = st.multiselect("Loài hoa hiển thị", species_names, default=species_names, key="species_filter")
    filtered = view[view["Loài hoa"].isin(selected_species)].copy()
    st.caption(f"Đang xem {len(filtered)}/{len(view)} mẫu. Các số đo sử dụng đơn vị cm.")
    if filtered.empty:
        st.info("Chọn ít nhất một loài để xem bảng và biểu đồ.")
    else:
        st.dataframe(filtered[features + ["Loài hoa"]].rename(columns=LABELS), hide_index=True, width="stretch")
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
    st.subheader("Cùng dữ liệu, cùng tập kiểm tra")
    st.caption("CV dùng 117 mẫu huấn luyện. Các chỉ số kiểm tra được tính từ 30 mẫu giữ riêng; không dùng chúng để huấn luyện.")
    selected_models = st.multiselect("Mô hình hiển thị", model_order, default=model_order, key="model_filter")
    chosen_table = comparison[comparison["Mô hình"].isin(selected_models)].copy()
    if chosen_table.empty:
        st.info("Chọn ít nhất một mô hình để xem kết quả.")
    else:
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
        st.markdown("#### 10-fold cross-validation")
        score_boxes(cv, selected_models, "Accuracy qua 10 fold trên 117 mẫu")
        st.caption("Chấm: từng fold; hình thoi trắng và nhãn xanh: trung bình CV. MLP được đánh giá bổ sung trên tập kiểm tra, chưa thuộc sáu mô hình CV.")
        st.markdown("#### Bootstrap accuracy")
        score_boxes(bootstrap, selected_models, "1.000 lần lấy mẫu lại từ 30 mẫu kiểm tra", accuracy_lookup)
        st.caption("Các mô hình được huấn luyện một lần. Hình thoi: trung bình bootstrap; nhãn xanh: accuracy kiểm tra ban đầu.")
        st.markdown("#### Các mẫu dự đoán đúng và sai")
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
    st.subheader("Nhập bốn số đo để dự đoán loài hoa")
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
        st.success(f"Loài dự đoán: {result['species']}")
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
    st.subheader("Khám phá bốn cụm trong 147 mẫu đã làm sạch")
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
    colors = {"1": "#3498db", "2": "#2ecc71", "3": "#e74c3c", "4": "#9b59b6"} if color_column == "Cụm" else SPECIES_COLORS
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
