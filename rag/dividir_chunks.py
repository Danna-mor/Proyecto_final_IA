"""
PASO 2 - Dividir en fragmentos (chunks).
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.config import TAMANO_FRAGMENTO, TRASLAPE
from rag.cargar_documento import CargarDocumento

class DividirChunks(object):
    def __init__(self):
        self.divisor = RecursiveCharacterTextSplitter(
            chunk_size=TAMANO_FRAGMENTO,
            chunk_overlap=TRASLAPE,
        )

    def dividir(self):
        doc = CargarDocumento()
        documentos = doc.cargar()
        fragmentos = self.divisor.split_documents(documentos)
        print(f"{len(documentos)} páginas -> {len(fragmentos)} fragmentos\n")

        for i, fragmento in enumerate(fragmentos):
            pagina = fragmento.metadata.get("page", 0) + 1
            print(f"Fragmento {i} | página {pagina} | {len(fragmento.page_content)} caracteres")

        # Mostrar dos fragmentos consecutivos para ver el traslape
        print("\n" + "=" * 60)
        print("FINAL del fragmento 0:")
        print("..." + fragmentos[0].page_content[-TRASLAPE:])
        print("\nINICIO del fragmento 1:")
        print(fragmentos[1].page_content[:TRASLAPE] + "...")

        return fragmentos