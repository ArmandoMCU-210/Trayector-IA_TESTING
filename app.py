import streamlit as st
import os
from database import MongoManager
from nlp_knn_logic import entrenar_modelo_knn, analizar_afinidad
from llm_groq_logic import obtener_saludo_inicial, evaluar_respuesta_usuario, PREGUNTAS, generar_explicacion_afinidad

st.set_page_config(page_title="Orientador Vocacional | Trayector-IA", layout="wide")

# --- INICIALIZACIÓN DE COMPONENTES ---
if "db_manager" not in st.session_state:
    st.session_state.db_manager = MongoManager()

@st.cache_resource
def iniciar_knn():
    return entrenar_modelo_knn('perfil_academico.csv')

vectorizador, modelo_knn, clases = iniciar_knn()

# --- MANEJO DE ESTADOS DE SESION ---
if "autenticado" not in st.session_state:
    st.session_state.autenticado = False
if "rol" not in st.session_state:
    st.session_state.rol = None

# --- CONTROL DE ACCESO (LOGIN) ---
if not st.session_state.autenticado:
    # --- PANTALLA PRINCIPAL (ESTUDIANTES) ---
    st.title("Acceso a Trayector-IA")
    st.markdown("Por favor, ingresa tu código de usuario para comenzar la entrevista.")
    
    codigo_input = st.text_input("Código de acceso:", type="default", key="input_estudiante")
    
    if st.button("Ingresar como Estudiante", use_container_width=True):
        if codigo_input:
            resultado = st.session_state.db_manager.verificar_usuario(codigo_input)
            if resultado["valido"]:
                st.session_state.autenticado = True
                st.session_state.usuario_id = codigo_input
                st.session_state.rol = "estudiante"
                st.success(resultado["mensaje"])
                st.rerun()
            else:
                st.error(resultado["mensaje"])
        else:
            st.warning("Escribe un código válido.")
            
    # --- BARRA LATERAL (ADMINISTRADOR) ---
    with st.sidebar:
        st.header("Panel de Administración")
        st.caption("Acceso exclusivo del sistema")
        
        admin_user = st.text_input("Usuario administrador:", key="input_adm_user")
        admin_pass = st.text_input("Contraseña:", type="password", key="input_adm_pass")
        
        if st.button("Ingresar como Admin", use_container_width=True):
            if admin_user and admin_pass:
                resultado = st.session_state.db_manager.autenticar_admin(admin_user, admin_pass)
                
                if resultado["valido"]:
                    st.session_state.autenticado = True
                    st.session_state.usuario_id = admin_user
                    st.session_state.rol = "admin"
                    st.rerun()
                else:
                    st.error(resultado["mensaje"])
            else:
                st.warning("Por favor, ingresa tanto el usuario como la contraseña.")
                
    st.stop()  # Detiene la ejecución si nadie ha iniciado sesión

# --- PANEL DE ADMINISTRACIÓN ---
if st.session_state.rol == "admin":
    st.title("Panel de Control Administrativo")
    st.write("Visión general de la base de datos de Trayector-IA.")
    
    col_izq, col_der = st.columns(2)
    
    with col_izq:
        st.subheader("Usuarios Registrados")
        usuarios_data = st.session_state.db_manager.obtener_todos_los_usuarios()
        if usuarios_data:
            st.dataframe(usuarios_data, use_container_width=True)
        else:
            st.info("No se encontraron usuarios.")
            
    with col_der:
        st.subheader("Resultados del Test")
        resultados_data = st.session_state.db_manager.obtener_todos_los_resultados()
        if resultados_data:
            st.dataframe(resultados_data, use_container_width=True)
        else:
            st.info("Aún no hay resultados guardados.")
            
    st.divider()
    if st.button("Cerrar Sesión", width='stretch'):
        st.session_state.clear()
        st.rerun()
        
    st.stop() # Evita que el admin vea la lógica del test

# --- LOGICA DEL TEST (SOLO PARA ESTUDIANTES) ---
st.title("Trayector-IA: Entrevista Vocacional")
st.caption(f"Usuario activo: {st.session_state.usuario_id}")

# Manejo de estado de la sesión para el chatbot
if "mensajes_chat" not in st.session_state:
    st.session_state.mensajes_chat = []
    
if "indice_pregunta" not in st.session_state:
    st.session_state.indice_pregunta = 0
    
if "respuestas_validas" not in st.session_state:
    st.session_state.respuestas_validas = []

if "test_finalizado_db" not in st.session_state:
    st.session_state.test_finalizado_db = False

# Mensaje de bienvenida inicial
if not st.session_state.mensajes_chat:
    with st.spinner("Conectando con Trayector-IA..."):
        saludo = obtener_saludo_inicial()
        st.session_state.mensajes_chat.append({"role": "assistant", "content": saludo})

# Mostrar historial de chat
for mensaje in st.session_state.mensajes_chat:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])

# --- PROCESAMIENTO DE RESULTADOS ---
if st.session_state.indice_pregunta >= len(PREGUNTAS):
    
    st.info("Entrevista finalizada. Procesando tu perfil...")
    
    with st.spinner("Ejecutando pipeline NLTK y calculando distancias KNN..."):
        resultados = analizar_afinidad(st.session_state.respuestas_validas, vectorizador, modelo_knn, clases)
        
    st.success("Análisis semántico completado.")
    
    if resultados:
        top_3_nombres = [res['Carrera'] for res in resultados[:3]]
        
        if not st.session_state.test_finalizado_db:
            st.session_state.db_manager.completar_test(st.session_state.usuario_id)
            st.session_state.db_manager.guardar_resultados(st.session_state.usuario_id, top_3_nombres)
            st.session_state.test_finalizado_db = True

        mejor_opcion = resultados[0]
        max_similitud = mejor_opcion['Similitud']
        carrera_ganadora = mejor_opcion['Carrera']
        
        if max_similitud < 60:
            st.error("Aviso importante: No hay una carrera en el Campus Ixtac que se ajuste perfectamente a tu perfil actual.")
        elif max_similitud < 80:
            st.warning("Nota: Perfil con afinidad moderada. Revisa las opciones sugeridas.")
        else:
            st.success("Alta afinidad detectada.")

        st.subheader("Tu Carrera Más Cercana")
        st.info(f"**{carrera_ganadora}** (Afinidad: {max_similitud}%)")
        
        with st.spinner("Generando explicación personalizada..."):
            explicacion = generar_explicacion_afinidad(st.session_state.respuestas_validas, carrera_ganadora, max_similitud)
            st.write(explicacion)
        
        st.divider()
        
        if len(resultados) > 1:
            st.subheader("Otras opciones en el campus")
            for res in resultados[1:]:
                st.progress(res['Similitud'] / 100.0, text=f"{res['Carrera']} - {res['Similitud']}%")
                
    if st.button("Cerrar Sesión", width='stretch'):
        st.session_state.clear()
        st.rerun()

# --- INPUT DEL CHAT ---
elif texto_usuario := st.chat_input("Escribe tu respuesta aquí..."):
    
    palabras = texto_usuario.split()
    cantidad_palabras = len(palabras)
    
    if cantidad_palabras < 10:
        st.warning(f"Respuesta muy corta. Necesitas al menos {10 - cantidad_palabras} palabras más.")
    else:
        st.session_state.mensajes_chat.append({"role": "user", "content": texto_usuario})
        with st.chat_message("user"):
            st.markdown(texto_usuario)
            
        with st.chat_message("assistant"):
            with st.spinner("Analizando tu respuesta..."):
                evaluacion = evaluar_respuesta_usuario(texto_usuario, st.session_state.indice_pregunta)
                st.markdown(evaluacion["mensaje"])
                st.session_state.mensajes_chat.append({"role": "assistant", "content": evaluacion["mensaje"]})
                
                if evaluacion["es_valida"]:
                    st.session_state.respuestas_validas.append(texto_usuario)
                    st.session_state.indice_pregunta += 1
                    if st.session_state.indice_pregunta >= len(PREGUNTAS):
                        st.rerun()