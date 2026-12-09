import threading
from flask import Flask, render_template, request, jsonify
from rag.ragcompleto import ModeloRAG

app = Flask(__name__)

# modelo cargado una sola vez (carga perezosa con candado)
rag = None
errCarga = None
cand = threading.Lock()

def obtRag():
    # crea el modelo la primera vez y lo reutiliza despues
    global rag, errCarga
    with cand:
        if rag is None:
            try:
                rag = ModeloRAG()
                errCarga = None
            except Exception as e:
                errCarga = str(e)
                raise
    return rag

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/estado")
def estado():
    # la interfaz pregunta esto para saber si el modelo ya esta listo
    return jsonify(listo=rag is not None, error=errCarga)

@app.route("/api/consultar", methods=["POST"])
def consultar():
    dat = request.get_json(silent=True) or {}
    preg = (dat.get("pregunta") or "").strip()

    if not preg:
        return jsonify(error="La pregunta está vacía."), 400

    try:
        resp, pags = obtRag().consultar(preg)
        # paginas sin repetir y conservando el orden
        pags = list(dict.fromkeys(pags or []))
        return jsonify(respuesta=resp, paginas=pags)
    except Exception as e:
        return jsonify(error=str(e)), 500


if __name__ == "__main__":
    # precarga el modelo en segundo plano para que la 1a pregunta sea rapida
    def precarga():
        try:
            obtRag()
        except Exception:
            pass

    threading.Thread(target=precarga, daemon=True).start()

    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)