/**
 * SaborIA – Lógica Frontend y Conexión con API REST
 * Desarrollado por Roberto (@Roberto) para SaborIA
 */

// URL base del backend API REST (a desarrollar por Nicolás en el puerto 8000)
const API_BASE = "http://localhost:8000";

// Datos por defecto (fallback precargado de models/metricas_regresion_logistica.json)
const METRICAS_FALLBACK = {
  accuracy: 0.6986,
  precision_weighted: 0.6989,
  recall_weighted: 0.6986,
  f1_weighted: 0.6980,
  matriz_confusion: [
    [27, 6, 9],
    [9, 12, 5],
    [10, 5, 63]
  ],
  baseline_dummy: {
    accuracy: 0.5342,
    f1_weighted: 0.3721
  }
};

const COMPARATIVA_MODELOS_FALLBACK = {
  modelo_produccion: "regresion_logistica",
  dummy_baseline: {
    nombre: "Baseline Dummy (Most Frequent)",
    accuracy: 0.5342,
    f1_macro: 0.2321,
    f1_weighted: 0.3721,
    aciertos_neutrales: 0,
    total_neutrales: 26
  },
  naive_bayes: {
    nombre: "Naive Bayes Multinomial",
    accuracy: 0.6986,
    f1_macro: 0.5829,
    f1_weighted: 0.6849,
    aciertos_neutrales: 6,
    total_neutrales: 26
  },
  regresion_logistica: {
    nombre: "Regresión Logística (TF-IDF)",
    accuracy: 0.6986,
    f1_macro: 0.6388,
    f1_weighted: 0.6980,
    aciertos_neutrales: 12,
    total_neutrales: 26
  }
};

const ERRORES_FALLBACK = [
  {
    etiqueta_real: "neutral",
    etiqueta_predicha: "negativo",
    confianza_predicha: 0.550,
    texto_resena: "Nos ofrecieron una mesa junto a la puerta que resultaba muy incómoda por las corrientes, aunque la comida estuvo aceptable.",
    explicacion: "El léxico negativo inicial ('muy incómoda') sobrepesó el término templado 'aceptable', llevando al clasificador hacia negativo."
  },
  {
    etiqueta_real: "positivo",
    etiqueta_predicha: "negativo",
    confianza_predicha: 0.557,
    texto_resena: "La carne estaba tan tierna que sospecho que fue masajeada por ángeles antes de llegar a la parrilla.",
    explicacion: "Uso de lenguaje hiperbólico y metafórico ('sospecho', 'masajeada') sin los adjetivos típicos de elogio directo, confundiendo la polaridad."
  },
  {
    etiqueta_real: "neutral",
    etiqueta_predicha: "negativo",
    confianza_predicha: 0.451,
    texto_resena: "La relación calidad-precio no es del todo competitiva comparada con locales similares.",
    explicacion: "La presencia de la negación ('no es del todo competitiva') fue interpretada como una crítica severa más que una valoración neutra/moderada."
  }
];

// Inicialización cuando carga el DOM
document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupPresets();
  setupPrediction();
  setupBatch();
  setupPipeline();
  setupAgent();
  checkApiHealth();
  renderMetrics(METRICAS_FALLBACK);
  renderModelsComparison(COMPARATIVA_MODELOS_FALLBACK);
  renderErrorCases(ERRORES_FALLBACK);
  initVisualEffects();
});

/* ==========================================================================
   1. Navegación por Pestañas (Tabs)
   ========================================================================== */
function setupTabs() {
  const tabs = document.querySelectorAll(".nav-tab");
  const panes = document.querySelectorAll(".tab-pane");

  tabs.forEach(tab => {
    tab.addEventListener("click", () => {
      const targetId = tab.getAttribute("data-tab");

      tabs.forEach(t => t.classList.remove("active"));
      panes.forEach(p => p.classList.remove("active"));

      tab.classList.add("active");
      const targetPane = document.getElementById(targetId);
      if (targetPane) {
        targetPane.classList.add("active");
      }
    });
  });

  // Contador de caracteres
  const textarea = document.getElementById("input-review");
  const counter = document.getElementById("char-counter");
  if (textarea && counter) {
    textarea.addEventListener("input", () => {
      counter.textContent = `${textarea.value.length} caracteres`;
    });
  }

  // Botón para saltar desde el resultado al visualizador de pipeline
  const btnJumpPipeline = document.getElementById("btn-ver-en-pipeline");
  if (btnJumpPipeline) {
    btnJumpPipeline.addEventListener("click", () => {
      const reviewText = document.getElementById("input-review").value.trim();
      document.getElementById("tab-btn-pipeline").click();
      if (reviewText) {
        const pipelineInput = document.getElementById("pipeline-text-input");
        pipelineInput.value = reviewText;
        document.getElementById("btn-ejecutar-pipeline").click();
      }
    });
  }
}

/* ==========================================================================
   2. Verificación de Salud de la API
   ========================================================================== */
async function checkApiHealth() {
  const badge = document.getElementById("api-status-badge");
  const statusText = document.getElementById("api-status-text");

  try {
    const res = await fetch(`${API_BASE}/health`, { method: "GET" });
    if (res.ok) {
      const data = await res.json();
      badge.style.borderColor = "rgba(16, 185, 129, 0.4)";
      statusText.innerHTML = `API Conectada • ${data.modelo_cargado ? "Modelo Activo" : "Sin Modelo"}`;
      fetchRemoteMetrics();
      fetchRemoteErrors();
    } else {
      throw new Error("HTTP error " + res.status);
    }
  } catch (err) {
    badge.style.borderColor = "rgba(245, 158, 11, 0.4)";
    statusText.textContent = "API Desconectada (Modo Local / Demo)";
  }
}

/* ==========================================================================
   3. Botones de Ejemplos Rápidos
   ========================================================================== */
function setupPresets() {
  const presetButtons = document.querySelectorAll(".btn-preset");
  const inputReview = document.getElementById("input-review");

  presetButtons.forEach(btn => {
    btn.addEventListener("click", () => {
      const text = btn.getAttribute("data-text");
      inputReview.value = text;
      document.getElementById("char-counter").textContent = `${text.length} caracteres`;
      ejecutarPrediccion(text);
    });
  });

  const btnLimpiar = document.getElementById("btn-limpiar");
  if (btnLimpiar) {
    btnLimpiar.addEventListener("click", () => {
      inputReview.value = "";
      document.getElementById("char-counter").textContent = "0 caracteres";
      document.getElementById("result-placeholder").classList.remove("hidden");
      document.getElementById("result-display").classList.add("hidden");
      resetAtmosphereTheme();
    });
  }
}

/* ==========================================================================
   4. Inferencia Individual
   ========================================================================== */
function setupPrediction() {
  const btnPredecir = document.getElementById("btn-predecir");
  const inputReview = document.getElementById("input-review");

  btnPredecir.addEventListener("click", () => {
    const texto = inputReview.value.trim();
    if (!texto) {
      alert("Por favor escribe una reseña antes de analizar.");
      inputReview.focus();
      return;
    }
    ejecutarPrediccion(texto);
  });
}

async function ejecutarPrediccion(texto) {
  const btn = document.getElementById("btn-predecir");
  const placeholder = document.getElementById("result-placeholder");
  const display = document.getElementById("result-display");

  btn.disabled = true;
  btn.textContent = "Evaluando...";

  try {
      const res = await fetch(`${API_BASE}/predict/logistic`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texto }),
    });

    if (!res.ok) {
      throw new Error(`Error en servidor: ${res.status}`);
    }

    const data = await res.json();
    renderResultadoInferencia(data);
  } catch (err) {
    console.warn("Fallo API, usando heurística local:", err);
    // Simulación local heurística elegante si la API no está en línea
    const dataLocal = inferenciaLocalSimulada(texto);
    renderResultadoInferencia(dataLocal);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analizar Sentimiento";
    placeholder.classList.add("hidden");
    display.classList.remove("hidden");
  }
}

function renderResultadoInferencia(data) {
  const badge = document.getElementById("sentiment-badge");
  const name = document.getElementById("sentiment-name");
  const conf = document.getElementById("confidence-value");

  const sent = data.sentimiento_predicho.toLowerCase();
  name.textContent = sent.toUpperCase();
  conf.textContent = `${(data.confianza * 100).toFixed(1)}%`;

  badge.className = "sentiment-badge";
  if (sent === "positivo") {
    badge.classList.add("badge-positivo");
  } else if (sent === "negativo") {
    badge.classList.add("badge-negativo");
  } else {
    badge.classList.add("badge-neutral");
  }
  updateAtmosphereTheme(sent);

  // Actualizar barras de probabilidades
  const probs = data.probabilidades || { positivo: 0.33, neutral: 0.33, negativo: 0.33 };
  const pPos = (probs.positivo || 0) * 100;
  const pNeu = (probs.neutral || 0) * 100;
  const pNeg = (probs.negativo || 0) * 100;

  document.getElementById("prob-val-positivo").textContent = `${pPos.toFixed(1)}%`;
  document.getElementById("prob-fill-positivo").style.width = `${pPos}%`;

  document.getElementById("prob-val-neutral").textContent = `${pNeu.toFixed(1)}%`;
  document.getElementById("prob-fill-neutral").style.width = `${pNeu}%`;

  document.getElementById("prob-val-negativo").textContent = `${pNeg.toFixed(1)}%`;
  document.getElementById("prob-fill-negativo").style.width = `${pNeg}%`;
}

function inferenciaLocalSimulada(texto) {
  const lower = texto.toLowerCase();
  let posScore = 0.33;
  let negScore = 0.33;
  let neuScore = 0.34;

  const palabrasPos = ["exquisita", "rico", "bueno", "excelente", "delicioso", "maravilloso", "impecable", "diez", "perfecto", "me encanto", "encantó", "genial"];
  const palabrasNeg = ["pésimo", "pesimo", "horrible", "malo", "mala", "frio", "fría", "tardaron", "groseros", "nunca", "desastre", "cruda", "sucio"];

  palabrasPos.forEach(p => { if (lower.includes(p)) posScore += 0.25; });
  palabrasNeg.forEach(p => { if (lower.includes(p)) negScore += 0.25; });

  if (lower.includes("no") || lower.includes("tampoco")) {
    negScore += 0.15;
  }

  const suma = posScore + negScore + neuScore;
  const probPos = posScore / suma;
  const probNeg = negScore / suma;
  const probNeu = neuScore / suma;

  let maxSent = "neutral";
  let maxConf = probNeu;
  if (probPos > probNeg && probPos > probNeu) {
    maxSent = "positivo";
    maxConf = probPos;
  } else if (probNeg > probPos && probNeg > probNeu) {
    maxSent = "negativo";
    maxConf = probNeg;
  }

  return {
    texto,
    sentimiento_predicho: maxSent,
    confianza: maxConf,
    probabilidades: {
      positivo: Number(probPos.toFixed(4)),
      neutral: Number(probNeu.toFixed(4)),
      negativo: Number(probNeg.toFixed(4)),
    }
  };
}

/* ==========================================================================
   5. Inferencia por Lotes (Masiva)
   ========================================================================== */
function setupBatch() {
  const toggle = document.getElementById("batch-toggle");
  const content = document.getElementById("batch-content");
  const btnUpload = document.getElementById("btn-upload-file");
  const fileInput = document.getElementById("batch-file-input");
  const btnBatchPredict = document.getElementById("btn-batch-predict");
  const batchTextarea = document.getElementById("batch-input");

  if (toggle && content) {
    toggle.addEventListener("click", () => {
      content.classList.toggle("collapsed");
      toggle.querySelector(".toggle-icon").textContent = content.classList.contains("collapsed") ? "▼" : "▲";
    });
  }

  if (btnUpload && fileInput) {
    btnUpload.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (file) {
        const reader = new FileReader();
        reader.onload = (evt) => {
          batchTextarea.value = evt.target.result;
        };
        reader.readAsText(file);
      }
    });
  }

  if (btnBatchPredict) {
    btnBatchPredict.addEventListener("click", async () => {
      const lines = batchTextarea.value
        .split("\n")
        .map(l => l.trim())
        .filter(l => l.length > 2);

      if (lines.length === 0) {
        alert("Ingresa al menos una reseña en el área de texto por lotes.");
        return;
      }

      btnBatchPredict.disabled = true;
      btnBatchPredict.textContent = "Procesando Lote...";

      try {
          const res = await fetch(`${API_BASE}/predict/logistic/batch`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ textos: lines }),
        });

        let data;
        if (res.ok) {
          data = await res.json();
        } else {
          data = lines.map(t => inferenciaLocalSimulada(t));
        }

        renderBatchTable(data);
      } catch (err) {
        const data = lines.map(t => inferenciaLocalSimulada(t));
        renderBatchTable(data);
      } finally {
        btnBatchPredict.disabled = false;
        btnBatchPredict.textContent = "Analizar Lote";
      }
    });
  }
}

function renderBatchTable(items) {
  const container = document.getElementById("batch-results-container");
  const tbody = document.getElementById("batch-table-body");
  const countBadge = document.getElementById("batch-count-badge");

  container.classList.remove("hidden");
  countBadge.textContent = `${items.length} reseñas procesadas`;
  tbody.innerHTML = "";

  items.forEach((item, idx) => {
    const tr = document.createElement("tr");
    const sent = item.sentimiento_predicho;
    const badgeClass = sent === "positivo" ? "badge-pos" : sent === "negativo" ? "badge-neg" : "badge-neu";

    tr.innerHTML = `
      <td><strong>${idx + 1}</strong></td>
      <td>${escapeHtml(item.texto)}</td>
      <td><span class="badge ${badgeClass}">${sent.toUpperCase()}</span></td>
      <td><strong>${(item.confianza * 100).toFixed(1)}%</strong></td>
      <td><code>+${((item.probabilidades?.positivo || 0) * 100).toFixed(0)}% / -${((item.probabilidades?.negativo || 0) * 100).toFixed(0)}%</code></td>
    `;
    tbody.appendChild(tr);
  });

  container.scrollIntoView({ behavior: "smooth" });
}

/* ==========================================================================
   6. Visualizador del Pipeline NLP Paso a Paso
   ========================================================================== */
function setupPipeline() {
  const btn = document.getElementById("btn-ejecutar-pipeline");
  const input = document.getElementById("pipeline-text-input");

  btn.addEventListener("click", () => {
    const texto = input.value.trim();
    if (!texto) {
      alert("Por favor ingresa un texto para ver la descomposición paso a paso.");
      input.focus();
      return;
    }
    ejecutarPipelineNLP(texto);
  });
}

async function ejecutarPipelineNLP(texto) {
  const btn = document.getElementById("btn-ejecutar-pipeline");
  btn.disabled = true;
  btn.textContent = "Procesando...";

  try {
    const res = await fetch(`${API_BASE}/preprocess`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texto }),
    });

    if (!res.ok) throw new Error("Error HTTP " + res.status);
    const data = await res.json();
    renderPipelineData(data);
  } catch (err) {
    console.warn("Fallo backend /preprocess, usando visualización local:", err);
    renderPipelineDataLocal(texto);
  } finally {
    btn.disabled = false;
    btn.textContent = "Inspeccionar NLP";
  }
}

function renderPipelineData(data) {
  document.getElementById("step-1-output").textContent = data.paso_1_normalizacion || "";
  renderTokenCloud("step-2-output", data.paso_2_tokenizacion || []);
  renderTokenCloud("step-3-output", data.paso_3_sin_stopwords || []);
  renderTokenCloud("step-4-output", data.paso_4_reduccion?.tokens || []);
  document.getElementById("step-5-output").textContent = data.paso_5_texto_final || "";

  const stats = data.estadisticas || {};
  document.getElementById("step-stats").innerHTML = `
    <span><strong>Tokens Iniciales:</strong> ${stats.total_tokens_iniciales || 0}</span>
    <span><strong>Tokens Filtrados:</strong> ${stats.total_tokens_filtrados || 0}</span>
    <span><strong>Reducción de Dimensionalidad:</strong> ${stats.reduccion_porcentual || 0}%</span>
  `;
}

function renderPipelineDataLocal(texto) {
  // Normalización simulada
  let norm = texto.toLowerCase()
    .replace(/[¡!]+/g, " [EXCLAMACION] ")
    .replace(/[¿?]+/g, " [INTERROGACION] ")
    .replace(/😋|😍|🍷/g, " delicioso ")
    .replace(/😡|🤬/g, " pésimo ");

  const tokens = norm.match(/[a-záéíóúüñ\[\]]+/gi) || [];
  const stopwords = new Set(["la", "el", "los", "las", "un", "una", "de", "en", "y", "a", "por", "con", "pero", "estuvo", "fue"]);
  const negaciones = new Set(["no", "ni", "nunca", "sin", "tampoco"]);

  const sinStopwords = tokens.filter(t => !stopwords.has(t));
  const lemas = sinStopwords.map(t => t.replace(/s$/, ""));

  renderPipelineData({
    paso_1_normalizacion: norm,
    paso_2_tokenizacion: tokens,
    paso_3_sin_stopwords: sinStopwords,
    paso_4_reduccion: { metodo: "lematizacion", tokens: lemas },
    paso_5_texto_final: lemas.join(" "),
    estadisticas: {
      total_tokens_iniciales: tokens.length,
      total_tokens_filtrados: sinStopwords.length,
      reduccion_porcentual: Math.round((1 - sinStopwords.length / (tokens.length || 1)) * 100),
    }
  });
}

function renderTokenCloud(elementId, tokens) {
  const container = document.getElementById(elementId);
  container.innerHTML = "";

  const negaciones = new Set(["no", "nunca", "ni", "sin", "tampoco"]);

  tokens.forEach(tok => {
    const chip = document.createElement("span");
    chip.className = "token-chip";
    chip.textContent = tok;

    if (negaciones.has(tok.toLowerCase())) {
      chip.classList.add("negation");
      chip.title = "Negación protegida en stopwords";
    } else if (tok.includes("[") && tok.includes("]")) {
      chip.classList.add("emoji-token");
    }

    container.appendChild(chip);
  });
}

/* ==========================================================================
   7. Dashboard de Métricas y Análisis de Errores
   ========================================================================== */
async function fetchRemoteMetrics() {
  try {
    const res = await fetch(`${API_BASE}/metrics`);
    if (res.ok) {
      const data = await res.json();
      renderMetrics(data.metricas_test);
      if (data.comparativa_modelos) {
        renderModelsComparison(data.comparativa_modelos);
      }
    }
  } catch (e) {
    console.log("Usando métricas locales precargadas.");
  }
}

function renderModelsComparison(comparativa) {
  const tbody = document.getElementById("models-comparison-body");
  if (!tbody || !comparativa) return;

  const filas = [
    { key: "dummy_baseline", data: comparativa.dummy_baseline, estado: "Línea Base", badge: "badge-neu", esProd: false },
    { key: "naive_bayes", data: comparativa.naive_bayes, estado: "Alternativo", badge: "badge-neu", esProd: false },
    { key: "regresion_logistica", data: comparativa.regresion_logistica, estado: "Producción", badge: "badge-pos", esProd: true }
  ].filter(item => item.data);

  tbody.innerHTML = "";
  filas.forEach(item => {
    const m = item.data;
    const tr = document.createElement("tr");
    if (item.esProd) tr.className = "row-selected";
    const totalNeu = m.total_neutrales || 26;
    const acc = `${(m.accuracy * 100).toFixed(2)}%`;
    const f1m = `${(m.f1_macro * 100).toFixed(2)}%`;
    const f1w = `${(m.f1_weighted * 100).toFixed(2)}%`;
    const neu = `${m.aciertos_neutrales ?? 0} / ${totalNeu}`;

    tr.innerHTML = `
      <td>${item.esProd ? `<strong>${escapeHtml(m.nombre)}</strong>` : escapeHtml(m.nombre)}</td>
      <td>${item.esProd ? `<strong>${acc}</strong>` : acc}</td>
      <td>${item.esProd ? `<strong>${f1m}</strong>` : f1m}</td>
      <td>${item.esProd ? `<strong>${f1w}</strong>` : f1w}</td>
      <td>${item.esProd ? `<strong>${neu}</strong>` : neu}</td>
      <td><span class="badge ${item.badge}">${item.estado}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderMetrics(metricas) {
  if (!metricas) return;

  const acc = (metricas.accuracy * 100).toFixed(2);
  const f1 = (metricas.f1_weighted * 100).toFixed(2);
  const prec = (metricas.precision_weighted * 100).toFixed(2);
  const rec = (metricas.recall_weighted * 100).toFixed(2);

  document.getElementById("kpi-accuracy").textContent = `${acc}%`;
  document.getElementById("kpi-f1").textContent = `${f1}%`;
  document.getElementById("kpi-precision").textContent = `${prec}%`;
  document.getElementById("kpi-recall").textContent = `${rec}%`;

  if (metricas.matriz_confusion) {
    const cm = metricas.matriz_confusion;
    document.getElementById("cell-0-0").textContent = cm[0][0];
    document.getElementById("cell-0-1").textContent = cm[0][1];
    document.getElementById("cell-0-2").textContent = cm[0][2];

    document.getElementById("cell-1-0").textContent = cm[1][0];
    document.getElementById("cell-1-1").textContent = cm[1][1];
    document.getElementById("cell-1-2").textContent = cm[1][2];

    document.getElementById("cell-2-0").textContent = cm[2][0];
    document.getElementById("cell-2-1").textContent = cm[2][1];
    document.getElementById("cell-2-2").textContent = cm[2][2];
  }
}

async function fetchRemoteErrors() {
  try {
    const res = await fetch(`${API_BASE}/errors`);
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data) && data.length > 0) {
        renderErrorCases(data);
      }
    }
  } catch (e) {
    console.log("Usando casos de error precargados.");
  }
}

function renderErrorCases(casos) {
  const container = document.getElementById("error-cases-container");
  if (!container) return;

  container.innerHTML = "";
  casos.forEach(item => {
    const card = document.createElement("div");
    card.className = "error-card";

    const badgeReal = item.etiqueta_real === "positivo" ? "badge-pos" : item.etiqueta_real === "negativo" ? "badge-neg" : "badge-neu";
    const badgePred = item.etiqueta_predicha === "positivo" ? "badge-pos" : item.etiqueta_predicha === "negativo" ? "badge-neg" : "badge-neu";

    card.innerHTML = `
      <div>
        <div class="error-tags-row">
          <span>Real: <span class="badge ${badgeReal}">${item.etiqueta_real.toUpperCase()}</span></span>
          <span>Predicho: <span class="badge ${badgePred}">${item.etiqueta_predicha.toUpperCase()}</span></span>
        </div>
        <p class="error-quote">"${escapeHtml(item.texto_resena)}"</p>
      </div>
      <div class="error-explanation">
        <strong>Causa del fallo:</strong> ${item.explicacion || "Discrepancia léxica entre modismos sutiles o sobrepeso de términos individuales."}
      </div>
    `;
    container.appendChild(card);
  });
}

function escapeHtml(text) {
  const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
  return String(text).replace(/[&<>"']/g, m => map[m]);
}

/* ==========================================================================
   Visual Effects: Canvas Partículas Reactivas, Cursor Spotlight y 3D Tilt
   ========================================================================== */
let canvasAnimationId = null;
let particleColorTheme = {
  primary: "rgba(99, 102, 241, ",
  secondary: "rgba(168, 85, 247, ",
  glowHex: "#6366f1"
};

function initVisualEffects() {
  initCursorSpotlight();
  initCardSpotlight();
  initInteractiveCanvas();
}

// 1. Cursor Spotlight Follower
function initCursorSpotlight() {
  const cursor = document.getElementById("cursor-glow");
  if (!cursor) return;

  let mouseX = window.innerWidth / 2;
  let mouseY = window.innerHeight / 2;
  let curX = mouseX;
  let curY = mouseY;

  window.addEventListener("mousemove", (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;
  });

  function renderCursor() {
    curX += (mouseX - curX) * 0.12;
    curY += (mouseY - curY) * 0.12;

    cursor.style.left = `${curX}px`;
    cursor.style.top = `${curY}px`;

    requestAnimationFrame(renderCursor);
  }
  renderCursor();
}

// 2. Card Spotlight (Borde perimetral interactivo 2D, TOTALMENTE PLANO y SIN distorsión 3D)
function initCardSpotlight() {
  const cards = document.querySelectorAll(".glass-card, .kpi-card, .pipeline-step-card");

  cards.forEach(card => {
    card.addEventListener("mousemove", (e) => {
      const rect = card.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;

      card.style.setProperty("--mouse-x", `${x}px`);
      card.style.setProperty("--mouse-y", `${y}px`);
    });

    card.addEventListener("mouseleave", () => {
      card.style.setProperty("--mouse-x", "-500px");
      card.style.setProperty("--mouse-y", "-500px");
    });
  });
}

// 3. Canvas de Fondo con Partículas Conectadas y Física de Repulsión
function initInteractiveCanvas() {
  const canvas = document.getElementById("bg-canvas");
  if (!canvas) return;

  const ctx = canvas.getContext("2d");
  let width = (canvas.width = window.innerWidth);
  let height = (canvas.height = window.innerHeight);

  window.addEventListener("resize", () => {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
  });

  const mouse = { x: -1000, y: -1000, radius: 150 };

  window.addEventListener("mousemove", (e) => {
    mouse.x = e.clientX;
    mouse.y = e.clientY;
  });

  window.addEventListener("mouseleave", () => {
    mouse.x = -1000;
    mouse.y = -1000;
  });

  // Crear partículas
  const numParticles = Math.min(Math.floor((width * height) / 22000), 55);
  const particles = [];

  class Particle {
    constructor() {
      this.x = Math.random() * width;
      this.y = Math.random() * height;
      this.size = Math.random() * 2.2 + 1;
      this.baseX = this.x;
      this.baseY = this.y;
      this.density = Math.random() * 20 + 2;
      this.vx = (Math.random() - 0.5) * 0.6;
      this.vy = (Math.random() - 0.5) * 0.6;
      this.alpha = Math.random() * 0.5 + 0.3;
    }

    draw() {
      ctx.beginPath();
      ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
      ctx.fillStyle = `${particleColorTheme.primary}${this.alpha})`;
      ctx.shadowBlur = 8;
      ctx.shadowColor = particleColorTheme.glowHex;
      ctx.fill();
      ctx.shadowBlur = 0;
    }

    update() {
      // Movimiento autónomo suave
      this.x += this.vx;
      this.y += this.vy;

      if (this.x < 0 || this.x > width) this.vx *= -1;
      if (this.y < 0 || this.y > height) this.vy *= -1;

      // Interacción con el cursor (repulsión elástica)
      const dx = mouse.x - this.x;
      const dy = mouse.y - this.y;
      const distance = Math.sqrt(dx * dx + dy * dy);

      if (distance < mouse.radius) {
        const forceDirectionX = dx / distance;
        const forceDirectionY = dy / distance;
        const maxDistance = mouse.radius;
        const force = (maxDistance - distance) / maxDistance;
        const directionX = forceDirectionX * force * this.density * 0.6;
        const directionY = forceDirectionY * force * this.density * 0.6;

        this.x -= directionX;
        this.y -= directionY;
      }
    }
  }

  for (let i = 0; i < numParticles; i++) {
    particles.push(new Particle());
  }

  function connectParticles() {
    for (let a = 0; a < particles.length; a++) {
      for (let b = a + 1; b < particles.length; b++) {
        const dx = particles[a].x - particles[b].x;
        const dy = particles[a].y - particles[b].y;
        const distance = Math.sqrt(dx * dx + dy * dy);

        if (distance < 130) {
          const opacity = (1 - distance / 130) * 0.22;
          ctx.strokeStyle = `${particleColorTheme.primary}${opacity})`;
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.moveTo(particles[a].x, particles[a].y);
          ctx.lineTo(particles[b].x, particles[b].y);
          ctx.stroke();
        }
      }
    }
  }

  function animate() {
    ctx.clearRect(0, 0, width, height);

    for (let i = 0; i < particles.length; i++) {
      particles[i].draw();
      particles[i].update();
    }
    connectParticles();

    canvasAnimationId = requestAnimationFrame(animate);
  }

  animate();
}

// 4. Reacción Dinámica de Iluminación Ambiental según el Sentimiento
function updateAtmosphereTheme(sentiment) {
  const glowTop = document.querySelector(".background-glow.top-left");
  const glowBottom = document.querySelector(".background-glow.bottom-right");
  const cursor = document.getElementById("cursor-glow");

  if (sentiment === "positivo") {
    particleColorTheme = {
      primary: "rgba(16, 185, 129, ",
      secondary: "rgba(52, 211, 153, ",
      glowHex: "#10b981"
    };
    if (glowTop) glowTop.style.background = "radial-gradient(circle, #059669 0%, rgba(16, 185, 129, 0.4) 40%, transparent 70%)";
    if (glowBottom) glowBottom.style.background = "radial-gradient(circle, #10b981 0%, rgba(52, 211, 153, 0.3) 40%, transparent 70%)";
    if (cursor) cursor.style.background = "radial-gradient(circle, rgba(16, 185, 129, 0.22) 0%, rgba(52, 211, 153, 0.08) 40%, transparent 70%)";
  } else if (sentiment === "negativo") {
    particleColorTheme = {
      primary: "rgba(239, 68, 68, ",
      secondary: "rgba(248, 113, 113, ",
      glowHex: "#ef4444"
    };
    if (glowTop) glowTop.style.background = "radial-gradient(circle, #dc2626 0%, rgba(239, 68, 68, 0.4) 40%, transparent 70%)";
    if (glowBottom) glowBottom.style.background = "radial-gradient(circle, #ef4444 0%, rgba(244, 63, 94, 0.3) 40%, transparent 70%)";
    if (cursor) cursor.style.background = "radial-gradient(circle, rgba(239, 68, 68, 0.22) 0%, rgba(248, 113, 113, 0.08) 40%, transparent 70%)";
  } else {
    particleColorTheme = {
      primary: "rgba(245, 158, 11, ",
      secondary: "rgba(251, 191, 36, ",
      glowHex: "#f59e0b"
    };
    if (glowTop) glowTop.style.background = "radial-gradient(circle, #d97706 0%, rgba(245, 158, 11, 0.4) 40%, transparent 70%)";
    if (glowBottom) glowBottom.style.background = "radial-gradient(circle, #f59e0b 0%, rgba(251, 191, 36, 0.3) 40%, transparent 70%)";
    if (cursor) cursor.style.background = "radial-gradient(circle, rgba(245, 158, 11, 0.22) 0%, rgba(251, 191, 36, 0.08) 40%, transparent 70%)";
  }
}

function resetAtmosphereTheme() {
  particleColorTheme = {
    primary: "rgba(99, 102, 241, ",
    secondary: "rgba(168, 85, 247, ",
    glowHex: "#6366f1"
  };
  const glowTop = document.querySelector(".background-glow.top-left");
  const glowBottom = document.querySelector(".background-glow.bottom-right");
  const cursor = document.getElementById("cursor-glow");

  if (glowTop) glowTop.style.background = "radial-gradient(circle, #6366f1 0%, rgba(139, 92, 246, 0.6) 40%, transparent 70%)";
  if (glowBottom) glowBottom.style.background = "radial-gradient(circle, #ec4899 0%, rgba(244, 63, 94, 0.5) 40%, transparent 70%)";
  if (cursor) cursor.style.background = "radial-gradient(circle, rgba(99, 102, 241, 0.15) 0%, rgba(168, 85, 247, 0.08) 35%, transparent 70%)";
}

/* ==========================================================================
   8. Agente Auditor IA (Plan-and-Execute + Paralelización)
   ========================================================================== */
function setupAgent() {
  const input = document.getElementById("agent-input");
  const counter = document.getElementById("agent-char-counter");
  const btnRun = document.getElementById("btn-run-agent");
  const btnClear = document.getElementById("btn-clear-agent");
  const btnRefreshLogs = document.getElementById("btn-refresh-agent-logs");
  const simCheckbox = document.getElementById("agent-simulate-failure");
  const presets = document.querySelectorAll(".btn-agent-preset");

  if (!input || !btnRun) return;

  input.addEventListener("input", () => {
    if (counter) counter.textContent = `${input.value.length} caracteres`;
  });

  presets.forEach(btn => {
    btn.addEventListener("click", () => {
      const texto = btn.getAttribute("data-text") || "";
      const simular = btn.getAttribute("data-simular-fallo") === "true";
      input.value = texto;
      if (counter) counter.textContent = `${texto.length} caracteres`;
      if (simCheckbox) simCheckbox.checked = simular;
      ejecutarAgenteAuditor(texto, simular);
    });
  });

  btnRun.addEventListener("click", () => {
    const texto = input.value.trim();
    if (!texto) {
      alert("Por favor escribe una solicitud para el agente.");
      input.focus();
      return;
    }
    ejecutarAgenteAuditor(texto, Boolean(simCheckbox && simCheckbox.checked));
  });

  if (btnClear) {
    btnClear.addEventListener("click", () => {
      input.value = "";
      if (counter) counter.textContent = "0 caracteres";
      if (simCheckbox) simCheckbox.checked = false;
      document.getElementById("agent-placeholder").classList.remove("hidden");
      document.getElementById("agent-result-display").classList.add("hidden");
      document.getElementById("agent-route-badge").textContent = "En espera";
    });
  }

  if (btnRefreshLogs) {
    btnRefreshLogs.addEventListener("click", cargarLogsAgente);
  }
}

async function ejecutarAgenteAuditor(solicitud, simularFalloPrediccion) {
  const btn = document.getElementById("btn-run-agent");
  const placeholder = document.getElementById("agent-placeholder");
  const display = document.getElementById("agent-result-display");

  btn.disabled = true;
  btn.textContent = "Orquestando agente...";

  try {
    const res = await fetch(`${API_BASE}/agent/audit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        solicitud,
        simular_fallo_prediccion: simularFalloPrediccion
      })
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Error HTTP ${res.status}`);
    }

    renderResultadoAgente(data);
    cargarLogsAgente();
  } catch (err) {
    document.getElementById("agent-route-badge").textContent = "ERROR DE CONEXION";
    document.getElementById("agent-patterns-row").innerHTML = "";
    document.getElementById("agent-user-message").textContent =
      `No se pudo ejecutar el agente en el backend: ${err.message}`;
    document.getElementById("agent-plan-section").classList.add("hidden");
    document.getElementById("agent-parallel-section").classList.add("hidden");
    document.getElementById("agent-predictions-section").classList.add("hidden");
    document.getElementById("agent-diagnosis-section").classList.add("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ejecutar Agente Auditor";
    placeholder.classList.add("hidden");
    display.classList.remove("hidden");
  }
}

function renderResultadoAgente(data) {
  document.getElementById("agent-route-badge").textContent = `${data.ruta} (${data.duracion_total_ms} ms)`;

  const patternsRow = document.getElementById("agent-patterns-row");
  patternsRow.innerHTML = (data.patrones_activados || [])
    .map(p => `<span class="tag-info">${escapeHtml(p)}</span>`)
    .join("");

  document.getElementById("agent-user-message").textContent = data.mensaje_usuario || "";

  // Plan de ejecución
  const planSection = document.getElementById("agent-plan-section");
  const planList = document.getElementById("agent-plan-list");
  const replanNote = document.getElementById("agent-replan-note");
  const pasos = (data.plan_ajustado && data.plan_ajustado.pasos) || [];

  planSection.classList.remove("hidden");
  planList.innerHTML = pasos.map(paso => {
    const extraClass = paso.agregado_por_replanificacion ? "plan-step-replanned" : "";
    const etiquetaExtra = paso.agregado_por_replanificacion ? " [Replanificado]" : "";
    return `<li class="${extraClass}"><strong>${escapeHtml(paso.accion)}</strong>${etiquetaExtra}: ${escapeHtml(paso.descripcion || "")}</li>`;
  }).join("");

  if (data.replanificacion && data.motivo_replanificacion) {
    replanNote.textContent = `Replanificación activada: ${data.motivo_replanificacion}`;
    replanNote.classList.remove("hidden");
  } else {
    replanNote.classList.add("hidden");
  }

  // Ejecución paralela
  const parallelSection = document.getElementById("agent-parallel-section");
  const parallelSummary = document.getElementById("agent-parallel-summary");
  if (data.ejecucion_paralela) {
    parallelSection.classList.remove("hidden");
    const ep = data.ejecucion_paralela;
    const ramas = ep.ramas || {};
    const detalleRamas = Object.entries(ramas).map(([nombre, info]) => {
      const tiempo = info.duracion_ms != null ? `${info.duracion_ms} ms` : "error";
      return `<div class="parallel-branch-pill"><span>${escapeHtml(nombre)}</span><strong>${escapeHtml(info.estado)} (${tiempo})</strong></div>`;
    }).join("");
    const ahorroTexto = ep.suma_secuencial_ms != null
      ? `Tiempo paralelo real: <strong>${ep.duracion_paralela_ms} ms</strong> frente a suma secuencial de <strong>${ep.suma_secuencial_ms} ms</strong>.`
      : `Tiempo paralelo medido: <strong>${ep.duracion_paralela_ms} ms</strong>.`;
    parallelSummary.innerHTML = `<p class="agent-meta-text">${ahorroTexto}</p><div class="parallel-branches-grid">${detalleRamas}</div>`;
  } else {
    parallelSection.classList.add("hidden");
  }

  // Predicciones reales de SaborIA
  const predSection = document.getElementById("agent-predictions-section");
  const predList = document.getElementById("agent-predictions-list");
  if (Array.isArray(data.predicciones_saboria) && data.predicciones_saboria.length > 0) {
    predSection.classList.remove("hidden");
    predList.innerHTML = data.predicciones_saboria.map(p => {
      const sent = p.sentimiento_predicho || "neutral";
      const badgeClass = sent === "positivo" ? "badge-pos" : sent === "negativo" ? "badge-neg" : "badge-neu";
      return `
        <div class="agent-pred-item">
          <span class="badge ${badgeClass}">${escapeHtml(sent.toUpperCase())} (${(p.confianza * 100).toFixed(1)}%)</span>
          <p>${escapeHtml(p.texto)}</p>
        </div>
      `;
    }).join("");
  } else {
    predSection.classList.add("hidden");
  }

  // Diagnóstico ejecutivo
  const diagSection = document.getElementById("agent-diagnosis-section");
  const diagBox = document.getElementById("agent-diagnosis-box");
  if (data.diagnostico) {
    diagSection.classList.remove("hidden");
    const d = data.diagnostico;
    const acciones = (d.acciones_recomendadas || [])
      .map(a => `<li>${escapeHtml(a)}</li>`)
      .join("");
    diagBox.innerHTML = `
      <p><strong>Nivel de riesgo:</strong> ${escapeHtml((d.nivel_riesgo || "").toUpperCase())}</p>
      <p><strong>Acciones recomendadas:</strong></p>
      <ul>${acciones}</ul>
      <p><strong>Respuesta sugerida al cliente:</strong> "${escapeHtml(d.respuesta_sugerida || "")}"</p>
    `;
  } else {
    diagSection.classList.add("hidden");
  }

  // Traza actual
  document.getElementById("agent-trace-output").textContent = JSON.stringify(data, null, 2);
}

async function cargarLogsAgente() {
  const out = document.getElementById("agent-trace-output");
  if (!out) return;
  try {
    const res = await fetch(`${API_BASE}/agent/logs?limite=5`);
    if (res.ok) {
      const data = await res.json();
      if (data.trazas && data.trazas.length > 0 && out.textContent.startsWith("Ejecuta el agente")) {
        out.textContent = JSON.stringify(data.trazas, null, 2);
      }
    }
  } catch (e) {
    console.warn("No se pudieron cargar trazas del agente:", e);
  }
}
