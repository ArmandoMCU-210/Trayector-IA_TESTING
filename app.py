import streamlit as st
import os
from nlp_knn_logic import entrenar_modelo_knn, analizar_afinidad
from llm_groq_logic import obtener_saludo_inicial, evaluar_respuesta_usuario, PREGUNTAS, generar_explicacion_afinidad

st.set_page_config(page_title="Orientador Vocacional | Trayector-IA", layout="wide")

# Inicializamos KNN en caché
@st.cache_resource
def iniciar_knn():
    # Actualizado para apuntar al archivo CSV
    return entrenar_modelo_knn('perfil_academico.csv')

vectorizador, modelo_knn, clases = iniciar_knn()

st.title("Trayector-IA: Entrevista Vocacional 🚀")
st.markdown("Conversa con nuestro agente. Tus respuestas serán analizadas semánticamente para encontrar tu carrera ideal.")

# Manejo de estado de la sesión para el chatbot
if "mensajes_chat" not in st.session_state:
    st.session_state.mensajes_chat = []
    
if "indice_pregunta" not in st.session_state:
    st.session_state.indice_pregunta = 0
    
if "respuestas_validas" not in st.session_state:
    st.session_state.respuestas_validas = []

# Mensaje de bienvenida inicial (solo se ejecuta una vez)
if not st.session_state.mensajes_chat:
    with st.spinner("Conectando con Trayector-IA..."):
        saludo = obtener_saludo_inicial()
        st.session_state.mensajes_chat.append({"role": "assistant", "content": saludo})

# Mostrar historial de chat
for mensaje in st.session_state.mensajes_chat:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])

# Si ya respondimos las 6 preguntas, mostramos resultados y ocultamos el input
if st.session_state.indice_pregunta >= len(PREGUNTAS):
    st.info("Entrevista finalizada. Procesando tu perfil...")
    
    with st.spinner("Ejecutando pipeline NLTK y calculando distancias KNN..."):
        resultados = analizar_afinidad(st.session_state.respuestas_validas, vectorizador, modelo_knn, clases)
        
    st.success("Análisis semántico completado.")
    
    if resultados:
        # Extraemos el mejor resultado para evaluar los umbrales
        mejor_opcion = resultados[0]
        max_similitud = mejor_opcion['Similitud']
        carrera_ganadora = mejor_opcion['Carrera']
        
        # Lógica de umbrales (<60% y <80%)
        if max_similitud < 60:
            st.error("⚠️ **Aviso importante:** Con base en tus respuestas, actualmente no existe una carrera en el Campus Ixtac que se ajuste de manera adecuada a tu perfil. Sin embargo, te mostramos la opción con la que tienes mayor cercanía relativa.")
        elif max_similitud < 80:
            st.warning("⚠️ **Nota:** Tu perfil no presenta una alta similitud con ninguna de las carreras de manera definitiva. A continuación, te mostramos las posibles opciones más cercanas a tus respuestas.")
        else:
            st.success("🎯 ¡Hemos encontrado carreras con un alto nivel de afinidad a tu perfil!")

        # Mostrar la mejor coincidencia siempre
        st.subheader("🏆 Tu Carrera Más Cercana")
        st.info(f"**{carrera_ganadora}** (Afinidad: {max_similitud}%)")
        
        # Generar explicación personalizada con Groq
        with st.spinner("Generando explicación personalizada basada en tus respuestas..."):
            explicacion = generar_explicacion_afinidad(st.session_state.respuestas_validas, carrera_ganadora, max_similitud)
            st.write(explicacion)
        
        st.divider()
        
        if len(resultados) > 1:
            st.subheader("📊 Otras opciones en el campus")
            for res in resultados[1:]:
                st.progress(res['Similitud'] / 100.0, text=f"{res['Carrera']} - {res['Similitud']}%")
                
    if st.button("Reiniciar Entrevista", width='stretch'):
        st.session_state.clear()
        st.rerun()

# Input del chat (solo se muestra si no hemos terminado)
elif texto_usuario := st.chat_input("Escribe tu respuesta aquí (MÍNIMO 10 palabras)..."):
    
    # 1. Contar las palabras ingresadas por el usuario
    palabras = texto_usuario.split()
    cantidad_palabras = len(palabras)
    
    # 2. Validar el mínimo de 100 palabras en la interfaz
    if cantidad_palabras < 10:
        palabras_faltantes = 10 - cantidad_palabras
        # Mostrar alerta directamente en la interfaz sin enviarlo al LLM
        st.warning(f"⚠️ **Tu respuesta es demasiado corta.** Has escrito {cantidad_palabras} palabras. Te faltan al menos {palabras_faltantes} palabras más para poder enviarla. ¡Por favor, detalla más tu respuesta!")
    
    else:
        # 3. Mostrar mensaje del usuario (solo si pasó la validación)
        st.session_state.mensajes_chat.append({"role": "user", "content": texto_usuario})
        with st.chat_message("user"):
            st.markdown(texto_usuario)
            
        # 4. Procesar con LLM
        with st.chat_message("assistant"):
            with st.spinner("Analizando tu respuesta..."):
                evaluacion = evaluar_respuesta_usuario(texto_usuario, st.session_state.indice_pregunta)
                
                st.markdown(evaluacion["mensaje"])
                st.session_state.mensajes_chat.append({"role": "assistant", "content": evaluacion["mensaje"]})
                
                # Si la respuesta fue validada por el LLM
                if evaluacion["es_valida"]:
                    st.session_state.respuestas_validas.append(texto_usuario)
                    st.session_state.indice_pregunta += 1
                    
                    # Si acabamos de responder la última pregunta, recargamos para mostrar resultados
                    if st.session_state.indice_pregunta >= len(PREGUNTAS):
                        st.rerun()