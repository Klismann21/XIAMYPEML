/* ==========================================================================
   XAI-EcoMYPE · Asistente de IA generativa (API de Gemini) para C6 y C7
   --------------------------------------------------------------------------
   Qué hace este archivo:
     1. Toma lo que el modelo ya calculó para el vendedor elegido en el tablero
        (KPIs, probabilidad de XGBoost, los 4 factores SHAP y las acciones del
        contrafactual DiCE).
     2. Arma un prompt con esos datos y se lo envía a la API de Gemini.
     3. Muestra la respuesta: una explicación en lenguaje simple para el dueño
        de la MYPE (cómo está, por qué y qué hacer).
   La IA generativa NO predice ni inventa nada: solo redacta en palabras simples
   los resultados del modelo de ML y de la explicación XAI.
   La clave de API se guarda solo en este navegador (localStorage).
   ========================================================================== */

const GEMINI_API = "https://generativelanguage.googleapis.com/v1beta";
const CLAVE_LS = "ecomype-gemini-clave";

// Instrucciones fijas para el modelo de lenguaje (rol y reglas).
const INSTRUCCIONES = `Eres un asesor de comercio electrónico para dueños de micro y pequeñas empresas (MYPES) de Lima.
Recibes los resultados de un modelo de aprendizaje automático explicable (XGBoost + SHAP + contrafactuales DiCE).
Redacta en español, con palabras sencillas, sin tecnicismos, en un máximo de 170 palabras y con tres partes:
1) "Cómo está tu tienda" (índice y probabilidad), 2) "Por qué" (los factores) y 3) "Qué te conviene hacer" (las acciones, en orden).
Usa SOLO los números que se te entregan; no inventes datos. Aclara en una frase que son asociaciones del modelo y que el efecto
se confirma con el seguimiento del trimestre siguiente.`;

// 1) Listar los modelos Gemini Flash de texto disponibles para la clave (los nombres cambian con el tiempo).
//    Devuelve una lista ordenada: si un modelo no tiene cuota o está saturado, se prueba el siguiente.
async function listarModelos(clave) {
  const r = await fetch(`${GEMINI_API}/models?pageSize=200`, { headers: { "x-goog-api-key": clave } });
  if (!r.ok) throw new Error(await mensajeError(r));
  const { models = [] } = await r.json();
  const aptos = models
    .filter((m) => (m.supportedGenerationMethods || []).includes("generateContent"))
    .map((m) => m.name.replace("models/", ""))
    // solo modelos de texto "gemini-<versión>-flash[-lite]" o sus alias "latest" (sin omni, gemma, imagen ni audio)
    .filter((n) => /^gemini-(\d+(\.\d+)?-)?flash(-lite)?(-preview)?(-latest)?$/.test(n));
  // orden: primero los "lite" (más cuota gratuita y menos demanda); dentro de cada uno, los estables por
  // versión (la más reciente primero), luego los alias "latest" y al final las versiones preview
  const version = (n) => parseFloat((n.match(/(\d+(?:\.\d+)?)/) || [0, -1])[1]);
  const grupo = (n) => n.includes("preview") ? 2 : version(n) < 0 ? 1 : 0;
  const lite = (n) => (n.includes("lite") ? 0 : 1);
  aptos.sort((a, b) => lite(a) - lite(b) || grupo(a) - grupo(b) || version(b) - version(a) || a.localeCompare(b));
  if (!aptos.length) throw new Error("La clave no tiene acceso a ningún modelo Gemini Flash.");
  return aptos;
}

// 2) Convertir los resultados del modelo en un texto que el LLM pueda leer.
function armarPrompt(c) {
  return [
    `Vendedor: ${c.alias}, trimestre ${c.trimestre}.`,
    `Índice de rendimiento actual: ${c.indice} de 100 (${c.etiqueta}; el umbral es la mediana de su grupo).`,
    `Probabilidad de rendimiento alto el próximo trimestre (XGBoost): ${c.probabilidad} (umbral de decisión ${c.umbral}).`,
    `Indicadores (KPIs): ${c.kpis.join("; ")}.`,
    `Factores con mayor contribución SHAP: ${c.factores.join("; ")}.`,
    `Acciones recomendadas (${c.fuente}): ${c.acciones.join(" ")}`,
  ].join("\n");
}

// 3) Llamar a la API de Gemini (método generateContent) y devolver el texto.
async function pedirExplicacion(clave, modelo, prompt) {
  const corte = new AbortController(), reloj = setTimeout(() => corte.abort(), 25000); // máximo 25 s por modelo
  let r;
  try {
    r = await fetch(`${GEMINI_API}/models/${modelo}:generateContent`, {
    method: "POST", signal: corte.signal,
    headers: { "Content-Type": "application/json", "x-goog-api-key": clave },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: INSTRUCCIONES }] },
      contents: [{ role: "user", parts: [{ text: prompt }] }],
      generationConfig: { temperature: 0.3 },
    }),
  });
  } catch (err) { const e = new Error(`El modelo ${modelo} no respondió a tiempo.`); e.estado = 0; throw e; }
  finally { clearTimeout(reloj); }
  if (!r.ok) { const e = new Error(await mensajeError(r)); e.estado = r.status; throw e; }
  const datos = await r.json();
  const texto = (datos.candidates?.[0]?.content?.parts || []).map((p) => p.text || "").join("").trim();
  if (!texto) throw new Error("La API no devolvió texto (posible bloqueo de contenido). Intenta de nuevo.");
  return texto;
}

async function mensajeError(r) {
  let d = ""; try { d = (await r.json()).error?.message || ""; } catch (e) {}
  if (r.status === 400 || r.status === 403) return `Clave de API no válida o sin permiso (${r.status}). ${d}`;
  if (r.status === 429) return `Ningún modelo tuvo cuota gratuita disponible. Espera un minuto y vuelve a intentar. Mensaje de Google: ${d.slice(0, 300)}`;
  if (r.status === 503 || r.status === 500) return `Los modelos de Gemini están saturados en este momento. Intenta de nuevo en un minuto. Mensaje de Google: ${d.slice(0, 200)}`;
  return `Error ${r.status} de la API de Gemini. ${d}`;
}

// Markdown mínimo -> HTML seguro (negritas y listas), escapando todo lo demás.
function aHTML(t) {
  const e = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const neg = (s) => e(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<i>$2</i>");
  let html = "", lista = false;
  for (const linea of t.split("\n")) {
    const l = linea.trim(), item = l.match(/^([-*•]|\d+[.)])\s+(.*)$/);
    if (item) { if (!lista) { html += "<ul class='lista'>"; lista = true; } html += `<li>${neg(item[2])}</li>`; continue; }
    if (lista) { html += "</ul>"; lista = false; }
    if (l) html += `<p>${neg(l.replace(/^#+\s*/, ""))}</p>`;
  }
  return html + (lista ? "</ul>" : "");
}

// Mensaje de espera con un indicador giratorio de Bootstrap.
const cargando = (t) => `<p class="nota mb-0 d-flex align-items-center gap-2"><span class="spinner-border spinner-border-sm" role="status"></span>${t}</p>`;

// Conectar los controles de la interfaz (se llama una vez al iniciar la página).
function iniciarAsistente(obtenerContexto) {
  const campo = document.querySelector("#ia-clave"), salida = document.querySelector("#ia-salida"), boton = document.querySelector("#ia-explicar");
  try { campo.value = localStorage.getItem(CLAVE_LS) || ""; } catch (e) {}
  let modelos = null, modelo = null;
  campo.addEventListener("change", () => { modelos = null; modelo = null; try { localStorage.setItem(CLAVE_LS, campo.value.trim()); } catch (e) {} });
  boton.addEventListener("click", async () => {
    const clave = campo.value.trim();
    if (!clave) { salida.innerHTML = "<p class='nota mb-0'><i class='bi bi-key me-1'></i>Pega primero tu clave de API de Gemini (es gratuita en aistudio.google.com).</p>"; return; }
    boton.disabled = true; salida.innerHTML = cargando("Consultando a Gemini…");
    try {
      modelos = modelos || await listarModelos(clave);
      const prompt = armarPrompt(obtenerContexto());
      // probar primero el modelo que ya funcionó; si uno no tiene cuota (429), no existe (404),
      // está saturado (500/503) o no responde a tiempo (0), pasar al siguiente
      const orden = modelo ? [modelo, ...modelos.filter((m) => m !== modelo)] : modelos;
      let texto = null, ultimo = null; const probados = [];
      for (const m of orden.slice(0, 12)) {
        salida.innerHTML = cargando(`Consultando a Gemini (${m})…`);
        try { texto = await pedirExplicacion(clave, m, prompt); modelo = m; break; }
        catch (err) { ultimo = err; probados.push(m); if (![0, 404, 429, 500, 503].includes(err.estado)) throw err; }
      }
      if (texto === null) throw new Error(`${ultimo.message} Modelos probados: ${probados.join(", ")}.`);
      salida.innerHTML = aHTML(texto) + `<p class="nota mb-0"><i class="bi bi-stars me-1"></i>Redactado por ${modelo} a partir de los resultados de XGBoost, SHAP y DiCE.</p>`;
    } catch (err) {
      salida.innerHTML = `<p class="text-danger small mb-0"><i class="bi bi-exclamation-triangle me-1"></i>${String(err.message).replace(/</g, "&lt;")}</p>`;
    } finally { boton.disabled = false; }
  });
}
