"""
PASO 0 - El problema: el modelo no conoce tus documentos.
"""
from langchain_ollama import ChatOllama
from rag.config import MODELO_CHAT

class SinRag:
    def __init__(self):
        self.modelo = ChatOllama(model=MODELO_CHAT, temp=0.1)

    def preguntar(self, pregunta):
    
        pregunta = "¿Cuántos años de vida tiene una medusa?"
        print("Pregunta:", pregunta)
        respuesta = self.modelo.invoke(pregunta)
        print("\nRespuesta del modelo SIN acceso al documento:\n")
        return respuesta.content