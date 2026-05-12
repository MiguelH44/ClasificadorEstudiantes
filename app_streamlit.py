import streamlit as st
import joblib
import pandas as pd
import numpy as np

# --- 1. Cargar el Modelo Entrenado ---
model_filename = 'modelo_desercion.pkl'
# Asegurarse de que el modelo exista, si no, informar al usuario.
try:
    model = joblib.load(model_filename)
except FileNotFoundError:
    st.error("Error: El archivo 'modelo_desercion.pkl' no se encontró. Asegúrate de haber guardado el modelo primero.")
    st.stop() # Detiene la ejecución de Streamlit si no se encuentra el modelo

# --- 2. Título de la Aplicación ---
st.title('Predicción de Deserción Estudiantil 🎓')
st.write('Ingrese los datos del estudiante para predecir si existe riesgo de deserción.')

# --- 3. Widgets para la Entrada de Variables ---

st.header('Datos del Estudiante')

edad = st.slider('Edad', min_value=18, max_value=29, value=20, step=1)
promedio = st.slider('Promedio (Escala 1.0 - 5.0)', min_value=1.0, max_value=5.0, value=3.0, step=0.1)
asistencia = st.slider('Tasa de Asistencia (0.0 - 1.0)', min_value=0.4, max_value=1.0, value=0.8, step=0.01)
horas_estudio = st.slider('Horas de Estudio Semanales', min_value=0, max_value=40, value=15, step=1)
uso_plataforma = st.slider('Uso de Plataforma (Escala 1 - 10)', min_value=1, max_value=10, value=5, step=1)
materias_perdidas = st.slider('Número de Materias Perdidas', min_value=0, max_value=5, value=0, step=1)

nivel_socioeconomico_map = {'Bajo': 0, 'Alto': 1}
nivel_socioeconomico_display = st.selectbox('Nivel Socioeconómico', options=list(nivel_socioeconomico_map.keys()), index=1)
nivel_socioeconomico = nivel_socioeconomico_map[nivel_socioeconomico_display]

trabaja_map = {'No': 0, 'Sí': 1}
trabaja_display = st.selectbox('¿Trabaja?', options=list(trabaja_map.keys()), index=0)
trabaja = trabaja_map[trabaja_display]

acceso_internet_map = {'No': 0, 'Sí': 1}
acceso_internet_display = st.selectbox('¿Tiene Acceso a Internet?', options=list(acceso_internet_map.keys()), index=1)
acceso_internet = acceso_internet_map[acceso_internet_display]

# --- 4. Botón de Predicción ---
if st.button('Predecir Deserción'):
    # Crear un DataFrame con los datos de entrada
    input_data = pd.DataFrame([[edad, promedio, asistencia, horas_estudio, uso_plataforma,
                                materias_perdidas, nivel_socioeconomico, trabaja, acceso_internet]],
                              columns=['edad', 'promedio', 'asistencia', 'horas_estudio', 'uso_plataforma',
                                       'materias_perdidas', 'nivel_socioeconomico', 'trabaja', 'acceso_internet'])

    # Realizar la predicción de probabilidad
    prediction_proba_positive = model.predict_proba(input_data)[0, 1]
    
    # Definir el umbral de 0.5 para la decisión de deserción
    threshold = 0.5
    
    st.header('Resultado de la Predicción')
    if prediction_proba_positive >= threshold:
        st.error('**¡RIESGO ALTO DE DESERCIÓN!**')
        st.write(f'El modelo predice una probabilidad de deserción de: **{prediction_proba_positive:.2f}**')
        st.write('Se recomienda una intervención temprana para este estudiante.')
    else:
        st.success('**BAJO RIESGO DE DESERCIÓN**')
        st.write(f'El modelo predice una probabilidad de deserción de: **{prediction_proba_positive:.2f}**')
        st.write('Este estudiante probablemente continuará sus estudios sin problemas de deserción.')

st.markdown("""
---
*Nota: Este modelo es una herramienta de apoyo y sus predicciones deben ser interpretadas con cautela y complementadas con el juicio profesional.*""")

