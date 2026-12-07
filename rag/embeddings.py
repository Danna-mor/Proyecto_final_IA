"""
PASO 3 - Embeddings: convertir texto en números.
"""
#?ollama pull

import math
from langchain_ollama import OllamaEmbeddings
from ollama import embeddings
from rag.config import MODELO_EMBEDDINGS

class ComparardorEmbeddings(object):
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model=MODELO_EMBEDDINGS)
    
    def similitud_coseno(self, a, b):
        producto = sum(x * y for x, y in zip(a, b))
        norma_a = math.sqrt(sum(x * x for x in a))
        norma_b = math.sqrt(sum(y * y for y in b))
        return producto / (norma_a * norma_b)

    def comparar(self):
        frases = [
        "El cuerpo de una medusa está formado por un 95 porciento de agua.",
        "La especie de mayor relevancia ecológica y comercial en México es la medusa bola de cañón",
        "Las medusas pueden vivir 100 años",
        "La receta lleva harina, huevo y azúcar.",
        ]

        pregunta = "¿Cuántos años de vida tiene una medusa?"

        vectores = self.embeddings.embed_documents(frases)
        vector_pregunta = self.embeddings.embed_query(pregunta)

        print(f"Cada texto se convierte en un vector de {len(vector_pregunta)} números.")
        print("Primeros 5 valores del vector de la pregunta:")
        print([round(v, 4) for v in vector_pregunta[:5]])

        print(f"\nPregunta: {pregunta}\n")
        print("Similitud con cada frase (de mayor a menor):")

        resultados = [
            (self.similitud_coseno(vector_pregunta, vector), frase)
            for vector, frase in zip(vectores, frases)
        ]
        for similitud, frase in sorted(resultados, reverse=True):
            print(f"  {similitud:.3f}  {frase}")