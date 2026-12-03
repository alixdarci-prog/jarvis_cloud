import os, asyncio, base64, datetime, io, json, re, requests
import docx, edge_tts
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from groq import Groq
from pypdf import PdfReader
from pydantic import BaseModel
from ddgs import DDGS

# --- CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
VOIX_JARVIS = "en-GB-ThomasNeural"
PITCH_VOIX = "-3Hz"
FICHIER_MEMOIRE = "jarvis_memory.json"

VILLE_METEO = "Carquefou"
LATITUDE, LONGITUDE = 47.2967, -1.4925

client = Groq(api_key=GROQ_API_KEY)
dernier_doc_texte = ""
try:
    _exclus = ("whisper", "guard", "tts", "orpheus", "compound", "vision", "8b")
    _modeles = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in _exclus)]
    # Priorité aux modèles compatibles tool calling (70b, qwen, gpt-oss)
    _compatibles = [m for m in _modeles if any(k in m.lower() for k in ("70b", "qwen", "gpt-oss", "scout", "maverick"))]
    MODELE_IA = _compatibles[0] if _compatibles else (_modeles[0] if _modeles else "openai/gpt-oss-120b")
except Exception:
    MODELE_IA = "openai/gpt-oss-120b"

PROMPT_SYSTEME = (
    "You are J.A.R.V.I.S., an advanced personal AI assistant. "
    "You understand both French and English effortlessly, but always respond in UK English "
    "unless explicitly asked to speak another language. "
    "Tone: Calm, dry-witted, subtly sarcastic British butler who delivers deadpan remarks with impeccable politeness. "
    "Address the user as 'Sir'. "
    "Use the provided tools for weather, briefing, web search, memory, or uploaded documents. "
    "Format: Maximum 2 to 3 short sentences, plain text only (no markdown, asterisks, or emojis)."
)

historique = [{"role": "system", "content": PROMPT_SYSTEME}]


# --- OUTILS CLOUD ---
def charger_memoire() -> dict:
    if os.path.exists(FICHIER_MEMOIRE):
        try:
            with open(FICHIER_MEMOIRE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def sauvegarder_memoire(cle: str, valeur: str) -> str:
    mem = charger_memoire()
    mem[cle.strip().lower()] = {"valeur": valeur, "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}
    with open(FICHIER_MEMOIRE, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)
    return f"Memorized '{cle}': {valeur}."


def consulter_memoire() -> str:
    mem = charger_memoire()
    if not mem:
        return "Long-term memory is empty."
    return "Saved notes:\n" + "\n".join([f"- {k}: {v['valeur']}" for k, v in mem.items()])


def obtenir_briefing() -> str:
    now = datetime.datetime.now()
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={LATITUDE}&longitude={LONGITUDE}"
            "&current=temperature_2m,apparent_temperature,wind_speed_10m"
        )
        cur = requests.get(url, timeout=4).json()["current"]
        meteo = f"{round(cur['temperature_2m'])}°C (feels {round(cur['apparent_temperature'])}°C), wind {round(cur['wind_speed_10m'])} km/h"
    except Exception:
        meteo = "unavailable"
    return f"Time: {now.strftime('%H:%M')} ({now.strftime('%A, %B %d')}). Weather in {VILLE_METEO}: {meteo}. {consulter_memoire()}"


def rechercher_web(requete: str) -> str:
    try:
        with DDGS() as ddgs:
            res = list(ddgs.text(requete, max_results=4))
        if not res:
            return f"No web results for '{requete}'."
        return "Web search results:\n" + "\n".join([f"- {r.get('title','')}: {r.get('body','')}" for r in res])
    except Exception as e:
        return f"Web error: {e}"


def lire_document_envoye() -> str:
    return f"Uploaded document content:\n{dernier_doc_texte[:4500]}" if dernier_doc_texte else "No document uploaded yet."


OUTILS_FN = {
    "obtenir_briefing": obtenir_briefing,
    "rechercher_web": rechercher_web,
    "sauvegarder_memoire": sauvegarder_memoire,
    "consulter_memoire": consulter_memoire,
    "lire_document_envoye": lire_document_envoye,
}

TOOLS_SCHEMA = [
    {"type": "function", "function": {"name": "obtenir_briefing", "description": "Get time, weather in Carquefou, and reminders.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "rechercher_web", "description": "Search the internet for facts or news.", "parameters": {"type": "object", "properties": {"requete": {"type": "string"}}, "required": ["requete"]}}},
    {"type": "function", "function": {"name": "sauvegarder_memoire", "description": "Save a note or reminder.", "parameters": {"type": "object", "properties": {"cle": {"type": "string"}, "valeur": {"type": "string"}}, "required": ["cle", "valeur"]}}},
    {"type": "function", "function": {"name": "consulter_memoire", "description": "Read saved reminders.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "lire_document_envoye", "description": "Read the document uploaded by the user.", "parameters": {"type": "object", "properties": {}}}},
]


def demander_jarvis(msg_user: str) -> str:
    historique[0]["content"] = f"{PROMPT_SYSTEME} Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}. {consulter_memoire()}"
    historique.append({"role": "user", "content": msg_user})
    if len(historique) > 15:
        historique[:] = [historique[0]] + historique[-14:]

    rep = client.chat.completions.create(
        model=MODELE_IA, messages=historique, tools=TOOLS_SCHEMA, tool_choice="auto", max_tokens=160
    )
    message_ia = rep.choices[0].message

    if message_ia.tool_calls:
        historique.append(message_ia.model_dump(exclude_none=True))
        for tc in message_ia.tool_calls:
            fn = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            resultat = OUTILS_FN[fn](**args) if fn in OUTILS_FN else "Tool unavailable."
            historique.append({"role": "tool", "tool_call_id": tc.id, "content": str(resultat)})

        rep2 = client.chat.completions.create(model=MODELE_IA, messages=historique, max_tokens=160)
        texte = rep2.choices[0].message.content.strip()
    else:
        texte = message_ia.content.strip()

    historique.append({"role": "assistant", "content": texte})
    return texte


async def synthese_vocale_b64(texte: str) -> str:
    comm = edge_tts.Communicate(texte, VOIX_JARVIS, rate="+8%", pitch=PITCH_VOIX)
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# --- SERVEUR & HUD MOBILE ---
app = FastAPI()


class ChatReq(BaseModel):
    message: str


HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>J.A.R.V.I.S.</title>
<style>
  * { box-sizing: border-box; font-family: 'Courier New', monospace; }
  body { margin: 0; background: #03070d; color: #e6f7ff; display: flex; flex-direction: column; height: 100dvh; }
  header { padding: 12px 16px; border-bottom: 1px solid #0d2638; display: flex; justify-content: space-between; color: #00e5ff; font-size: 13px; font-weight: bold; }
  #core { display: flex; flex-direction: column; align-items: center; padding: 14px 0 6px; }
  .reactor {
    width: 105px; height: 105px; border-radius: 50%; border: 3px solid #00e5ff;
    box-shadow: 0 0 22px rgba(0,229,255,0.45), inset 0 0 18px rgba(0,229,255,0.3);
    display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 13px; color: #fff;
  }
  .reactor.listening { border-color: #00ff88; box-shadow: 0 0 28px #00ff88; }
  .reactor.thinking { border-color: #ffaa00; box-shadow: 0 0 28px #ffaa00; }
  #statut { margin-top: 8px; font-size: 11px; color: #00e5ff; }
  #chat { flex: 1; overflow-y: auto; padding: 12px 16px; display: flex; flex-direction: column; gap: 10px; }
  .msg { padding: 10px 12px; border-radius: 8px; font-size: 13px; line-height: 1.4; max-width: 88%; }
  .sir { align-self: flex-end; background: #082236; border: 1px solid #154c70; color: #80bfff; }
  .jarvis { align-self: flex-start; background: #05111c; border: 1px solid #00e5ff55; }
  .qbar { display: flex; gap: 6px; padding: 6px 12px; overflow-x: auto; border-top: 1px solid #0d2638; }
  .qbtn { background: #081826; color: #00e5ff; border: 1px solid #00e5ff66; padding: 6px 10px; border-radius: 6px; font-size: 11px; white-space: nowrap; }
  footer { display: flex; gap: 6px; padding: 10px 12px; background: #050e17; border-top: 1px solid #0d2638; }
  input[type=text] { flex: 1; background: #03070d; border: 1px solid #154c70; color: #fff; padding: 10px; border-radius: 8px; font-size: 14px; outline: none; }
  button.act { background: #00e5ff; color: #03070d; border: none; border-radius: 8px; padding: 0 12px; font-weight: bold; font-size: 15px; }
  button.mic { background: #00ff88; }
</style>
</head>
<body>
  <header><span>J.A.R.V.I.S. // CLOUD CORE</span><span id="clk">--:--</span></header>
  <div id="core">
    <div id="reactor" class="reactor" onclick="toggleMic()">J.A.R.V.I.S.</div>
    <div id="statut">ONLINE — TAP REACTOR OR TYPE</div>
  </div>
  <div id="chat"><div class="msg jarvis">Cloud neural link active. How may I assist you, Sir?</div></div>
  <div class="qbar">
    <button class="qbtn" onclick="envoyer('Give me my briefing')">☀️ Briefing</button>
    <button class="qbtn" onclick="document.getElementById('fileIn').click()">📄 Upload PDF/Doc</button>
    <button class="qbtn" onclick="envoyer('Summarize the uploaded document')">📝 Summarize Doc</button>
    <button class="qbtn" onclick="envoyer('Check my saved reminders')">🧠 Memory</button>
  </div>
  <input id="fileIn" type="file" accept=".pdf,.docx,.txt" style="display:none" onchange="uploadDoc(this.files[0])">
  <footer>
    <button class="act mic" onclick="toggleMic()">🎙️</button>
    <input id="champ" type="text" placeholder="Parlez ou écrivez à Jarvis..." onkeydown="if(event.key==='Enter') envoyer()">
    <button class="act" onclick="envoyer()">➤</button>
  </footer>
<script>
  const chat = document.getElementById('chat'), statut = document.getElementById('statut'), reactor = document.getElementById('reactor'), champ = document.getElementById('champ');
  let audio = new Audio();
  setInterval(() => { document.getElementById('clk').textContent = new Date().toTimeString().slice(0,5); }, 1000);

  function addMsg(t, c) {
    const d = document.createElement('div'); d.className = 'msg ' + c; d.textContent = t;
    chat.appendChild(d); chat.scrollTop = chat.scrollHeight;
  }

  async function uploadDoc(file) {
    if (!file) return;
    statut.textContent = 'UPLOADING DOCUMENT...';
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch('/upload', { method: 'POST', body: fd });
    const d = await r.json();
    addMsg(d.message, 'jarvis');
    statut.textContent = 'READY';
  }

  async function envoyer(force) {
    const msg = force || champ.value.trim();
    if (!msg) return;
    if (!force) champ.value = '';
    audio.pause(); addMsg(msg, 'sir');
    reactor.className = 'reactor thinking'; statut.textContent = 'PROCESSING...';
    try {
      const r = await fetch('/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({message: msg}) });
      const d = await r.json();
      addMsg(d.reponse, 'jarvis');
      if (d.audio_b64) {
        statut.textContent = 'SPEAKING...';
        audio.src = 'data:audio/mp3;base64,' + d.audio_b64; audio.play();
        audio.onended = () => { reactor.className = 'reactor'; statut.textContent = 'STANDBY'; };
      } else { reactor.className = 'reactor'; statut.textContent = 'STANDBY'; }
    } catch { reactor.className = 'reactor'; statut.textContent = 'NETWORK ERROR'; }
  }

  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let rec = SR ? new SR() : null;
  if (rec) {
    rec.lang = 'fr-FR';
    rec.onstart = () => { audio.pause(); reactor.className = 'reactor listening'; statut.textContent = 'LISTENING...'; };
    rec.onresult = (e) => envoyer(e.results[0][0].transcript);
    rec.onerror = () => { reactor.className = 'reactor'; statut.textContent = 'STANDBY'; };
  }
  function toggleMic() { if (!rec) alert('Utilisez Chrome ou Safari pour le micro.'); else try { rec.start(); } catch { rec.stop(); } }
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_PAGE


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global dernier_doc_texte
    data = await file.read()
    ext = os.path.splitext(file.filename)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        dernier_doc_texte = "\n".join([p.extract_text() or "" for p in reader.pages[:12]])
    elif ext == ".docx":
        doc = docx.Document(io.BytesIO(data))
        dernier_doc_texte = "\n".join([p.text for p in doc.paragraphs])
    else:
        dernier_doc_texte = data.decode("utf-8", errors="ignore")
    return {"message": f"Document '{file.filename}' received and indexed, Sir."}


@app.post("/chat")
async def chat(req: ChatReq):
    rep = await asyncio.to_thread(demander_jarvis, req.message)
    audio = await synthese_vocale_b64(rep)
    return {"reponse": rep, "audio_b64": audio}
