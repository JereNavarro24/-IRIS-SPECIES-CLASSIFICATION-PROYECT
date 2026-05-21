# Iris Species Classification

Universidad de la Costa - Data Mining  
Docente: Jose Escorcia-Gutierrez, Ph.D.

## Integrantes
- Jeremia Navarro

## Descripcion
Dashboard interactivo para clasificar especies de flores Iris
usando Random Forest entrenado con el dataset clasico de 150 muestras.

## Video de presentacion
(https://youtu.be/KRwSRq7A65Y)

## Enlace en stramlit
(https://2a9t2dpmndwfnjicz9vw9b.streamlit.app/)

## Workflow
1. Comprension de datos
2. Preprocesamiento con StandardScaler
3. Modelado con Random Forest (200 arboles)
4. Validacion con hold-out 80/20 y Cross-Validation 5-fold
5. Evaluacion con Accuracy, Precision, Recall y F1
6. Dashboard con Streamlit y Plotly

## Como ejecutar

### Instalar dependencias
pip install -r requirements.txt

### Ejecutar la app
streamlit run Proyect.py