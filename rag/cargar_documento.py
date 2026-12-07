"""
PASO 1 - Cargar el documento.
"""
#!pip install -U langchain_community pypdf

from langchain_community.document_loaders import PyPDFLoader
from rag.config import RUTA_PDF

class CargarDocumento(object):
    def __init__(self):
        self.loader = PyPDFLoader(RUTA_PDF)

    def cargar(self):
        documentos = self.loader.load()
        print(f"Se cargaron {len(documentos)} documentos (uno por página).\n")

        return documentos
        """
        for doc in documentos:
            print("-" * 60)
            print("Metadata:", doc.metadata)
            print(f"Caracteres: {len(doc.page_content)}")
            print("Inicio del texto:")
            print(doc.page_content[:200], "...")
        """