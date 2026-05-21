"""
IRIS SPECIES CLASSIFICATION DASHBOARD
Universidad de la Costa - Data Mining
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Iris Species Classifier",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        text-align: center;
        color: #4A90D9;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 2px solid #4A90D9;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-top: 1rem;
    }
    .species-name {
        font-size: 2rem;
        font-weight: 800;
        color: #7EB8F7;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df, iris

@st.cache_resource
def train_model():
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)

    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted"), 4),
        "Recall":    round(recall_score(y_test, y_pred, average="weighted"), 4),
        "F1 Score":  round(f1_score(y_test, y_pred, average="weighted"), 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    importances = model.feature_importances_
    cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5)

    return model, scaler, metrics, cm, importances, cv_scores, iris.target_names

df, iris_raw = load_data()
model, scaler, metrics, cm, importances, cv_scores, target_names = train_model()

SPECIES_COLOR = {
    "setosa": "#EF553B",
    "versicolor": "#00CC96",
    "virginica": "#636EFA"
}

st.sidebar.markdown("## Iris Classifier")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navegacion",
    ["Inicio", "Prediccion", "Metricas", "Visualizaciones"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** 150 muestras - 3 especies - 4 features")
st.sidebar.markdown("**Modelo:** Random Forest (200 arboles)")
st.sidebar.markdown(f"**CV Score:** {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

if page == "Inicio":
    st.markdown('<p class="main-title">Iris Species Classification</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Universidad de la Costa - Data Mining - Random Forest</p>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    for col, (name, val) in zip([col1, col2, col3, col4], metrics.items()):
        col.metric(label=name, value=f"{val*100:.1f}%")

    st.markdown("---")
    st.markdown("### Descripcion del Proyecto")
    st.markdown("""
    El dataset Iris contiene **150 muestras** de flores pertenecientes a tres especies:
    *Iris setosa*, *Iris versicolor* e *Iris virginica*.

    Cada muestra tiene **4 caracteristicas numericas**:
    longitud y ancho del sepalo, y longitud y ancho del petalo.

    El objetivo es entrenar un modelo capaz de predecir la especie
    de una flor a partir de esas cuatro medidas.
    """)

    st.markdown("### Workflow del Proyecto")
    st.markdown("""
    1. **Comprension de los datos** — estadisticas descriptivas, distribuciones por clase
    2. **Preprocesamiento** — verificacion de valores nulos, normalizacion con StandardScaler
    3. **Modelado** — Random Forest con 200 estimadores y random_state fijo
    4. **Validacion** — division 80/20 estratificada + Cross-Validation de 5 pliegues
    5. **Evaluacion** — Accuracy, Precision, Recall, F1 y matriz de confusion
    6. **Dashboard** — visualizacion interactiva con Streamlit y Plotly
    """)

    st.markdown("### Vista previa del dataset")
    st.dataframe(df.head(10), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total muestras", 150)
    c2.metric("Caracteristicas", 4)
    c3.metric("Clases", 3)

elif page == "Prediccion":
    st.markdown("## Predecir Especie de Iris")
    st.markdown("Ingresa las medidas de la flor para obtener una prediccion en tiempo real.")
    st.markdown("---")

    col_form, col_result = st.columns([1, 1.4])

    with col_form:
        st.markdown("### Medidas de la flor (cm)")
        sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.8, 0.1)
        sepal_width  = st.slider("Sepal Width",  2.0, 4.5, 3.0, 0.1)
        petal_length = st.slider("Petal Length", 1.0, 7.0, 3.7, 0.1)
        petal_width  = st.slider("Petal Width",  0.1, 2.5, 1.2, 0.1)

        predict_btn = st.button("Predecir Especie", use_container_width=True, type="primary")

    with col_result:
        if predict_btn:
            sample   = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            sample_s = scaler.transform(sample)
            pred_idx = model.predict(sample_s)[0]
            pred_prob = model.predict_proba(sample_s)[0]
            pred_name = target_names[pred_idx]

            st.markdown(f"""
            <div class="prediction-box">
                <div class="species-name">Iris {pred_name.capitalize()}</div>
                <div style="color:#aaa; margin-top:8px">
                    Confianza: {pred_prob[pred_idx]*100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Probabilidades por clase")
            prob_df = pd.DataFrame({
                "Especie": target_names,
                "Probabilidad": pred_prob
            })
            fig_prob = px.bar(
                prob_df, x="Especie", y="Probabilidad",
                color="Especie",
                color_discrete_map={n: SPECIES_COLOR[n] for n in target_names},
                text=[f"{p*100:.1f}%" for p in pred_prob],
                range_y=[0, 1]
            )
            fig_prob.update_traces(textposition="outside")
            fig_prob.update_layout(
                showlegend=False, height=300,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_prob, use_container_width=True)
        else:
            st.info("Ajusta los sliders y presiona Predecir Especie para ver el resultado.")

    # Grafico 3D
    if predict_btn:
        st.markdown("---")
        st.markdown("### Posicion de la muestra en espacio 3D")
        st.caption("Ejes: Petal Length / Petal Width / Sepal Length")

        fig3d = px.scatter_3d(
            df,
            x="petal length (cm)",
            y="petal width (cm)",
            z="sepal length (cm)",
            color="species",
            color_discrete_map=SPECIES_COLOR,
            opacity=0.6,
            title="Dataset completo + nueva muestra"
        )
        fig3d.add_trace(go.Scatter3d(
            x=[petal_length],
            y=[petal_width],
            z=[sepal_length],
            mode="markers",
            marker=dict(
                size=14, color="yellow", symbol="diamond",
                line=dict(color="white", width=2)
            ),
            name="Nueva muestra"
        ))
        fig3d.update_layout(height=550, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3d, use_container_width=True)

elif page == "Metricas":
    st.markdown("## Metricas del Modelo")
    st.markdown("---")

    cols = st.columns(4)
    for col, (name, val) in zip(cols, metrics.items()):
        col.markdown(f"""
        <div style="background:#1e1e2e; border-radius:12px; padding:20px;
                    text-align:center; border:1px solid #333;">
            <div style="font-size:1.8rem; font-weight:700; color:#7EB8F7">
                {val*100:.1f}%
            </div>
            <div style="color:#aaa; font-size:0.9rem">{name}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Matriz de Confusion")
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicho", y="Real", color="Conteo"),
            x=list(target_names),
            y=list(target_names),
            text_auto=True,
            color_continuous_scale="Blues"
        )
        fig_cm.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.markdown("### Importancia de Caracteristicas")
        feat_df = pd.DataFrame({
            "Feature": iris_raw.feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            feat_df, x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Blues",
            text=[f"{v:.3f}" for v in feat_df["Importance"]]
        )
        fig_imp.update_traces(textposition="outside")
        fig_imp.update_layout(
            height=380, showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("### Cross-Validation (5-fold)")
    cv_df = pd.DataFrame({
        "Fold": [f"Fold {i+1}" for i in range(len(cv_scores))],
        "Accuracy": cv_scores
    })
    fig_cv = px.bar(
        cv_df, x="Fold", y="Accuracy",
        color="Accuracy",
        color_continuous_scale="Viridis",
        text=[f"{v:.3f}" for v in cv_scores],
        range_y=[0.9, 1.01]
    )
    fig_cv.add_hline(
        y=cv_scores.mean(), line_dash="dash",
        annotation_text=f"Media: {cv_scores.mean():.3f}",
        line_color="red"
    )
    fig_cv.update_traces(textposition="outside")
    fig_cv.update_layout(
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_cv, use_container_width=True)

elif page == "Visualizaciones":
    st.markdown("## Analisis Exploratorio del Dataset")
    st.markdown("---")

    st.markdown("### Distribucion de Caracteristicas por Especie")
    feature = st.selectbox("Selecciona una caracteristica:", iris_raw.feature_names)
    fig_hist = px.histogram(
        df, x=feature, color="species",
        barmode="overlay", opacity=0.7,
        color_discrete_map=SPECIES_COLOR,
        nbins=25
    )
    fig_hist.update_layout(
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Scatter Matrix")
        fig_sm = px.scatter_matrix(
            df,
            dimensions=iris_raw.feature_names,
            color="species",
            color_discrete_map=SPECIES_COLOR,
            opacity=0.7
        )
        fig_sm.update_traces(diagonal_visible=False, marker=dict(size=4))
        fig_sm.update_layout(height=480, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_sm, use_container_width=True)

    with col2:
        st.markdown("### Box Plot")
        fig_box = px.box(
            df.melt(id_vars="species", var_name="Feature", value_name="cm"),
            x="Feature", y="cm", color="species",
            color_discrete_map=SPECIES_COLOR
        )
        fig_box.update_layout(
            height=480,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_tickangle=-20
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("### Violin Plot - Petal Length por Especie")
    fig_violin = px.violin(
        df, y="petal length (cm)", x="species",
        color="species", box=True, points="all",
        color_discrete_map=SPECIES_COLOR
    )
    fig_violin.update_layout(
        height=420, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_violin, use_container_width=True)

    st.markdown("### Estadisticas Descriptivas")
    st.dataframe(df.describe().round(2), use_container_width=True)