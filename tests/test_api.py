
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_inicio():
    respuesta = client.get("/")

    assert respuesta.status_code == 200
    assert respuesta.json()["estado"] == "activo"


def test_prediccion_positiva():
    respuesta = client.post(
        "/predecir",
        json={
            "texto": "La comida estaba deliciosa y la atención fue excelente."
        },
    )

    assert respuesta.status_code == 200
    assert respuesta.json()["sentimiento"] == "positivo"


def test_prediccion_negativa():
    respuesta = client.post(
        "/predecir",
        json={
            "texto": "La comida estaba fría, la atención fue pésima y esperamos demasiado tiempo."
        },
    )

    assert respuesta.status_code == 200
    assert respuesta.json()["sentimiento"] == "negativo"


def test_resena_vacia():
    respuesta = client.post(
        "/predecir",
        json={"texto": ""},
    )

    assert respuesta.status_code == 422


def test_resena_solo_espacios():
    respuesta = client.post(
        "/predecir",
        json={"texto": "   "},
    )

    assert respuesta.status_code == 400


def test_sin_campo_texto():
    respuesta = client.post(
        "/predecir",
        json={},
    )

    assert respuesta.status_code == 422


def test_health_check():
    respuesta = client.get("/health")

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["estado"] == "operativo"
    assert datos["modelo_cargado"] is True
    assert datos["modelo_logistico_cargado"] is True


def test_predecir_excede_longitud():
    respuesta = client.post(
        "/predecir",
        json={"texto": "a" * 2001},
    )

    assert respuesta.status_code == 422


def test_predict_logistic_valido():
    respuesta = client.post(
        "/predict/logistic",
        json={"texto": "La comida estuvo deliciosa y la atención excelente."},
    )

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert datos["modelo"] == "regresion_logistica"
    assert datos["sentimiento_predicho"] in {"positivo", "neutral", "negativo"}
    assert 0.0 <= datos["confianza"] <= 1.0
    assert abs(sum(datos["probabilidades"].values()) - 1.0) < 1e-4


def test_predict_logistic_vacio_y_espacios():
    resp_vacio = client.post("/predict/logistic", json={"texto": ""})
    resp_espacios = client.post("/predict/logistic", json={"texto": "   "})

    assert resp_vacio.status_code == 422
    assert resp_espacios.status_code == 400


def test_predict_logistic_excede_longitud():
    respuesta = client.post(
        "/predict/logistic",
        json={"texto": "x" * 2001},
    )

    assert respuesta.status_code == 422


def test_predict_logistic_batch_valido():
    respuesta = client.post(
        "/predict/logistic/batch",
        json={
            "textos": [
                "Excelente comida y ambiente agradable.",
                "Pésimo servicio, comida fría.",
            ]
        },
    )

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert len(datos) == 2
    assert all("sentimiento_predicho" in item for item in datos)


def test_predict_logistic_batch_validaciones():
    resp_vacio = client.post("/predict/logistic/batch", json={"textos": []})
    resp_blancos = client.post("/predict/logistic/batch", json={"textos": ["   ", "\n"]})
    resp_largo = client.post("/predict/logistic/batch", json={"textos": ["z" * 2001]})

    assert resp_vacio.status_code == 422
    assert resp_blancos.status_code == 400
    assert resp_largo.status_code == 400


def test_preprocess_paso_a_paso_conserva_negacion():
    respuesta = client.post(
        "/preprocess",
        json={"texto": "¡La comida no estuvo buena!"},
    )

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert "paso_1_normalizacion" in datos
    assert "paso_2_tokenizacion" in datos
    assert "no" in datos["paso_3_sin_stopwords"]
    assert datos["paso_4_reduccion"]["metodo"] == "lematizacion"
    assert "paso_5_texto_final" in datos


def test_preprocess_excede_longitud():
    respuesta = client.post(
        "/preprocess",
        json={"texto": "b" * 2001},
    )

    assert respuesta.status_code == 422


def test_obtener_metricas_y_comparativa():
    respuesta = client.get("/metrics")

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert "metricas_test" in datos
    assert "comparativa_baseline" in datos
    assert "comparativa_modelos" in datos
    assert "naive_bayes" in datos["comparativa_modelos"]
    assert "regresion_logistica" in datos["comparativa_modelos"]


def test_obtener_errores():
    respuesta = client.get("/errors")

    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert isinstance(datos, list)
    assert len(datos) > 0
