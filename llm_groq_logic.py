import json
import os
from dotenv import load_dotenv
from groq import Groq

# Cargar variables de entorno
load_dotenv()

# Inicializamos el cliente aquí, que es donde realmente se hacen las peticiones
cliente_groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

PREGUNTAS = [
    "¿Qué tipo de problemas o proyectos te apasiona resolver en tu día a día, y qué herramientas o métodos utilizas para abordarlos?",
    "Cuando trabajas en equipo para alcanzar un objetivo, ¿qué rol sueles asumir y cómo manejas las diferencias de opinión o los obstáculos?",
    "¿Qué temas o materias disfrutas investigar por tu cuenta, incluso si no son obligatorios, y por qué te llaman la atención?",
    "¿Cómo te visualizas impactando a la sociedad o al sector productivo en los próximos 10 años a través de tu trabajo profesional?",
    "Si tuvieras recursos ilimitados para fundar una organización o dirigir un proyecto a gran escala, ¿cuál sería el propósito principal de tu empresa y qué valores la guiarían?",
    "¿Prefieres enfocarte en optimizar procesos existentes, en crear soluciones tecnológicas desde cero, o en planificar y ejecutar obras tangibles? (Describe detalladamente el porqué de tu elección)."
]

def obtener_saludo_inicial():
    """Genera un saludo dinámico y lanza la primera pregunta."""
    prompt = f"""Eres Trayector-IA, un orientador vocacional empático. 
    Saluda al estudiante con entusiasmo, explícale brevemente que le harás unas preguntas para encontrar su carrera ideal mediante Inteligencia Artificial, y formula esta primera pregunta: "{PREGUNTAS[0]}"
    Responde directamente, sin texto adicional."""
    
    respuesta = cliente_groq.chat.completions.create(
        messages=[{"role": "system", "content": prompt}],
        model="llama-3.3-70b-versatile",
        temperature=0.7,
        max_tokens=250,
    )
    return respuesta.choices[0].message.content

def evaluar_respuesta_usuario(respuesta_usuario, indice_actual):
    """Evalúa si la respuesta es útil y formula la siguiente pregunta o pide más detalles."""
    pregunta_actual = PREGUNTAS[indice_actual]
    
    # Determinamos cuál es la siguiente pregunta (si existe)
    siguiente_pregunta = PREGUNTAS[indice_actual + 1] if indice_actual + 1 < len(PREGUNTAS) else "Ninguna, el test ha finalizado."
    
    prompt_sistema = f"""Eres Trayector-IA, un experto en orientación vocacional.
    El usuario acaba de responder a esta pregunta: "{pregunta_actual}"
    Respuesta del usuario: "{respuesta_usuario}"
    
    Tu tarea:
    1. Evalúa la respuesta. ¿Es demasiado corta (menos de 10-15 palabras), ambigua o irrelevante?
    2. Si es MALA/CORTA: Genera un mensaje empático pidiendo que profundice más y vuelve a hacerle la misma pregunta actual.
    3. Si es BUENA/ÚTIL: Haz un comentario validando su respuesta de forma natural y formula la siguiente pregunta: "{siguiente_pregunta}". Si la siguiente pregunta es "Ninguna...", despídete e indica que vas a procesar sus resultados.
    
    DEBES responder estrictamente en formato JSON con dos claves:
    - "es_valida": booleano (true si la respuesta fue buena, false si fue mala/corta).
    - "mensaje": string (tu respuesta conversacional hacia el usuario).
    """

    respuesta = cliente_groq.chat.completions.create(
        messages=[{"role": "system", "content": prompt_sistema}],
        model="llama-3.3-70b-versatile",
        temperature=0.5,
        response_format={"type": "json_object"}
    )
    
    return json.loads(respuesta.choices[0].message.content)

def generar_explicacion_afinidad(respuestas, carrera_detectada, porcentaje):
    """Genera una explicación personalizada de por qué el usuario tiene afinidad con la carrera."""
    # Formateamos las respuestas para darle contexto exacto al LLM
    contexto_respuestas = "\n".join([f"Pregunta: {PREGUNTAS[i]}\nRespuesta del usuario: {respuestas[i]}" for i in range(len(respuestas))])
    
    prompt = f"""Eres Trayector-IA, un orientador vocacional experto.
    El modelo matemático de NLP acaba de determinar que el estudiante tiene una afinidad del {porcentaje}% con la carrera: {carrera_detectada}.
    
    Aquí está el historial de la entrevista:
    {contexto_respuestas}
    
    Tu tarea: Redacta un párrafo (máximo 4-5 líneas) dirigiéndote al estudiante (en segunda persona, 'tú'). 
    Explícale de manera clara y objetiva por qué su perfil se alinea con {carrera_detectada}. 
    Menciona explícitamente detalles que él/ella escribió en sus respuestas para justificar esta decisión.
    IMPORTANTE: No inventes datos ni asumas cosas que el estudiante no haya dicho. Mantén un tono alentador y profesional.
    """
    
    respuesta = cliente_groq.chat.completions.create(
        messages=[{"role": "system", "content": prompt}],
        model="llama-3.3-70b-versatile",
        temperature=0.6, # Temperatura moderada para mantener precisión sin perder fluidez
        max_tokens=300,
    )
    return respuesta.choices[0].message.content