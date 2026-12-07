from rag.sinrag import SinRag
from rag.cargar_documento import CargarDocumento
from rag.dividir_chunks import DividirChunks
from rag.embeddings import ComparardorEmbeddings
from rag.buscar import Buscar
from rag.ragcompleto import ModeloRAG

class MenuRag(object):
    def __init__(self):
        pass

    def display_menu(self):
        print("RAG Menu:")
        print("1. Modelo sin conocimiento de tus documentos ")
        print("2. Cargar Documentos")
        print("3. Dividir documentos en fragmentos o chunks")
        print("4. Embeddings: convertir el texto en numeros")
        print("5. Almacen vectorial y busqueda semantica")
        print("6. RAG completo: recuperar + generar")
        print("0. Salir")

    def handle_choice(self, choice):
        if choice == "1":
            sinrag = SinRag()
            pregunta=""
            respuesta=sinrag.preguntar(pregunta)
            print(respuesta)

        elif choice == "2":
            cargar_documento = CargarDocumento()
            cargar_documento.cargar()
            
        elif choice == "3":
            dividir_chunks = DividirChunks()
            dividir_chunks.dividir()
            
        elif choice == "4":
            embeddings = ComparardorEmbeddings()
            embeddings.comparar()
            
        elif choice == "5":
            buscar = Buscar()
            buscar.buscar()

        elif choice == "6":
            rag = ModeloRAG()
            rag.generar_respuesta()

        elif choice == "0":
            print("Saliendo del programa...")
        else:
            print("Opcion invalida.")