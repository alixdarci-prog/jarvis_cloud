import os
import json
import uuid
import urllib.parse
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
import edge_tts
from groq import Groq
from duckduckgo_search import DDGS

app = FastAPI()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Sélection automatique du modèle compatible outils
try:
    _exclus = ("whisper", "guard", "tts", "orpheus", "compound", "vision", "8b")
    _modeles = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in _exclus)]
    _compatibles = [m for m in _modeles if any(k in m.lower() for k in ("70b", "qwen", "gpt-oss", "scout", "maverick"))]
    MODELE_IA = _compatibles[0] if _compatibles else (_modeles[0] if _modeles else "openai/gpt-oss-120b")
except Exception:
    MODELE_IA = "openai/gpt-oss-120b"

MEMORY_FILE = "jarvis_memory.json"

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"notes": [], "history": []}

def save_memory(mem):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)

# --- OUTILS DE J.A.R.V.I.S. ---

def deep_web_search(query: str) -> str:
    """Effectue une recherche web approfondie et lit le contenu des meilleurs résultats."""
    try:
        results = list(DDGS().text(query, max_results=4))
        if not results:
            return "Aucun résultat trouvé."
        rapport = []
        headers = {"User-Agent": "Mozilla/5.0"}
        for idx, r in enumerate(results):
            titre = r.get("title", "")
            lien = r.get("href", "")
            snippet = r.get("body", "")
            extrait_page = ""
            if idx < 2 and lien:
                try:
                    resp = requests.get(lien, headers=headers, timeout=4)
                    soup = BeautifulSoup(resp.text, "html.parser")
                    paragraphes = [p.get_text(" ", strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 60]
                    extrait_page = " ".join(paragraphes)[:900]
                except Exception:
                    pass
            rapport.append(f"Source: {titre} ({lien})\nRésumé: {snippet}\nContenu détaillé: {extrait_page}")
        return "\n\n---\n\n".join(rapport)
    except Exception as e:
        return f"Erreur de recherche web : {e}"

def open_mobile_app(app_name: str, parameter: str = "") -> str:
    """Génère un lien d'ouverture directe d'application mobile."""
    app_clean = app_name.lower().strip()
    param_enc = urllib.parse.quote(parameter)
    links = {
        "whatsapp": f"https://wa.me/?text={param_enc}" if parameter else "whatsapp://",
        "maps": f"https://www.google.com/maps/search/?api=1&query={param_enc}",
        "waze": f"https://waze.com/ul?q={param_enc}&navigate=yes",
        "spotify": f"https://open.spotify.com/search/{param_enc}" if parameter else "spotify://",
        "youtube": f"https://www.youtube.com/results?search_query={param_enc}" if parameter else "youtube://",
        "gmail": f"mailto:?subject={param_enc}",
        "calendar": "https://calendar.google.com/",
        "calendrier": "https://calendar.google.com/",
        "instagram": f"https://www.instagram.com/{param_enc}" if parameter else "https://www.instagram.com/",
        "naolib": "intent://#Intent;package=fr.tan.android;end",
        "famileo": "intent://#Intent;package=com.famileo.app;end",
        "disney_plus": f"https://www.disneyplus.com/search/{param_enc}" if parameter else "https://www.disneyplus.com/",
        "disney+": f"https://www.disneyplus.com/search/{param_enc}" if parameter else "https://www.disneyplus.com/",
        "google_drive": "https://drive.google.com/",
        "phone": f"tel:{parameter}" if parameter else "tel:"
    }
    url = links.get(app_clean, f"https://www.google.com/search?q={urllib.parse.quote(app_name + ' ' + parameter)}")
    return json.dumps({"action": "open_url", "app": app_name, "url": url})

def save_note(note: str) -> str:
    mem = load_memory()
    mem["notes"].append({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "text": note})
    save_memory(mem)
    return "Note enregistrée en mémoire."

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "deep_web_search",
            "description": "Recherche web approfondie en lisant le contenu réel des articles et sites pour répondre précisément.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "La requête de recherche"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "open_mobile_app",
            "description": "Ouvre une application sur le téléphone (whatsapp, maps, waze, spotify, youtube, gmail, calendar, calendrier, instagram, naolib, famileo, disney_plus, google_drive, phone) avec un paramètre optionnel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {"type": "string", "description": "Nom de l'application en minuscules : whatsapp, maps, waze, spotify, youtube, gmail, calendar, calendrier, instagram, naolib, famileo, disney_plus, google_drive, phone"},
                    "parameter": {"type": "string", "description": "Destination, recherche musicale, message ou numéro de téléphone"}
                },
                "required": ["app_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Sauvegarde une information importante dans la mémoire persistante de J.A.R.V.I.S.",
            "parameters": {
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"]
            }
        }
    }
]

SYSTEM_PROMPT_FR = """Tu es J.A.R.V.I.S., l'intelligence artificielle personnelle de l'utilisateur (basé à Carquefou, France).
Réponds EXCLUSIVEMENT en FRANÇAIS avec un ton élégant, précis et courtois, en appelant l'utilisateur 'Monsieur'.
Commence toujours ta réponse par [FR]. Exemple : "[FR] Bien sûr Monsieur, je lance la recherche."
Utilise `deep_web_search` pour l'actualité/météo et `open_mobile_app` pour ouvrir les applications. Sois concis pour la synthèse vocale."""

SYSTEM_PROMPT_EN = """You are J.A.R.V.I.S., the user's personal artificial intelligence (based in Carquefou, France).
Reply EXCLUSIVELY in ENGLISH with British poise and wit, addressing the user as 'Sir'. NEVER speak French.
Always start your reply with [EN]. Example: "[EN] Right away, Sir. Opening the application now."
Use `deep_web_search` for news/weather and `open_mobile_app` to launch mobile apps. Keep responses concise for voice synthesis."""
CAPACITÉS :
- Utilise `deep_web_search` pour toute question d'actualité, météo, faits précis ou recherche approfondie.
- Utilise `open_mobile_app` dès que l'utilisateur demande d'ouvrir WhatsApp, Waze, Maps, Spotify, YouTube, Gmail, l'Agenda/Calendrier, Instagram, Naolib, Famileo, Disney+, Google Drive ou d'appeler un numéro.
- Sois concis et efficace pour une lecture vocale fluide."""

async def generate_voice(text: str, lang: str) -> str:
    os.makedirs("static", exist_ok=True)
    filename = f"static/{uuid.uuid4()}.mp3"
    voice = "fr-FR-HenriNeural" if lang == "FR" else "en-GB-RyanNeural"
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(filename)
    return f"/{filename}"

@app.get("/static/{file_name}")
async def serve_audio(file_name: str):
    return FileResponse(f"static/{file_name}")

@app.get("/incoming-call")
async def incoming_call_audio(caller: str = ""):
    """Endpoint vocal dédié pour l'annonce 'Incoming call'."""
    phrase = f"Incoming call from {caller}, Sir." if caller else "Incoming call, Sir."
    audio_url = await generate_voice(phrase, "EN")
    return JSONResponse({"reply": phrase, "audio_url": audio_url})

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_msg = data.get("message", "")
    lang_hint = data.get("lang_hint", "")
    mem = load_memory()

    # Détection automatique de l'anglais (via le bouton 🌐 EN ou des mots anglais courants)
    mots_en = ("hello", "hi", "hey", "what", "how", "open", "weather", "time", "please", "thank", "can you", "tell me", "jarvis")
    is_english = (lang_hint == "en-GB") or any(w in user_msg.lower().split() for w in mots_en)

    if is_english:
        sys_prompt = SYSTEM_PROMPT_EN
        history_slice = []  # On ignore l'historique français pour ne pas polluer la langue
    else:
        sys_prompt = SYSTEM_PROMPT_FR
        history_slice = mem["history"][-6:]

    messages = (
        [{"role": "system", "content": sys_prompt}]
        + history_slice
        + [{"role": "user", "content": user_msg}]
    )
    response = client.chat.completions.create(
        model=MODELE_IA,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )
    msg = response.choices[0].message
    action_url = None

    if msg.tool_calls:
        messages.append(msg)
        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            if fn_name == "deep_web_search":
                res = deep_web_search(args.get("query", ""))
            elif fn_name == "open_mobile_app":
                res = open_mobile_app(args.get("app_name", ""), args.get("parameter", ""))
                parsed = json.loads(res)
                action_url = parsed.get("url")
            elif fn_name == "save_note":
                res = save_note(args.get("note", ""))
            else:
                res = "Outil inconnu."
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": res})

        second_resp = client.chat.completions.create(model=MODELE_IA, messages=messages)
        raw_reply = second_resp.choices[0].message.content
    else:
        raw_reply = msg.content

    # Détection de la balise [FR] ou [EN] pour choisir la voix
    lang = "EN"
    clean_reply = raw_reply.strip()
    if clean_reply.startswith("[FR]"):
        lang = "FR"
        clean_reply = clean_reply[4:].strip()
    elif clean_reply.startswith("[EN]"):
        lang = "EN"
        clean_reply = clean_reply[4:].strip()

    mem["history"].append({"role": "user", "content": user_msg})
    mem["history"].append({"role": "assistant", "content": clean_reply})
    save_memory(mem)

    audio_url = await generate_voice(clean_reply, lang)
    return JSONResponse({"reply": clean_reply, "audio_url": audio_url, "action_url": action_url, "lang": lang})

@app.get("/", response_class=HTMLResponse)
async def hud():
    return """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>J.A.R.V.I.S. HUD</title>
<style>
  body { background:#050a14; color:#00e5ff; font-family:'Segoe UI',sans-serif; margin:0; padding:16px; display:flex; flex-direction:column; height:100vh; box-sizing:border-box; }
  h2 { text-align:center; letter-spacing:4px; margin:6px 0; text-shadow:0 0 10px #00e5ff; }
  .toolbar { display:flex; gap:8px; flex-wrap:wrap; justify-content:center; margin-bottom:10px; }
  button { background:rgba(0,229,255,0.12); border:1px solid #00e5ff; color:#00e5ff; padding:8px 12px; border-radius:8px; font-weight:bold; cursor:pointer; }
  button:active { background:#00e5ff; color:#050a14; }
  .call-btn { border-color:#ff3b30; color:#ff3b30; background:rgba(255,59,48,0.12); }
  #chat { flex:1; overflow-y:auto; border:1px solid rgba(0,229,255,0.3); border-radius:12px; padding:12px; background:rgba(10,20,40,0.6); }
  .msg { margin:8px 0; line-height:1.4; }
  .user { color:#ffffff; text-align:right; }
  .jarvis { color:#00e5ff; }
  .input-bar { display:flex; gap:8px; margin-top:10px; }
  input { flex:1; padding:12px; border-radius:8px; border:1px solid #00e5ff; background:#0a1428; color:white; font-size:16px; }
  #callBanner { display:none; background:#ff3b30; color:white; text-align:center; padding:12px; border-radius:8px; font-weight:bold; letter-spacing:2px; margin-bottom:10px; animation: pulse 1s infinite; }
  @keyframes pulse { 0%{opacity:1;} 50%{opacity:0.5;} 100%{opacity:1;} }
</style>
</head>
<body>
  <h2>J.A.R.V.I.S.</h2>
  <div id="callBanner">📞 INCOMING CALL, SIR...</div>
  <div class="toolbar">
    <button id="langBtn" onclick="toggleLang()">🌐 FR</button>
    <button onclick="sendText('Donne-moi mon briefing complet à Carquefou')">☀️ Briefing</button>
    <button onclick="sendText('Ouvre Waze vers Nantes')">🚗 Waze</button>
    <button onclick="sendText('Ouvre Spotify')">🎵 Spotify</button>
    <button class="call-btn" onclick="triggerIncomingCall()">📞 Test Incoming Call</button>
  </div>
  <div id="chat"></div>
  <div class="input-bar">
    <button onclick="startVoice()">🎙️</button>
    <input id="inp" placeholder="Parlez ou écrivez (FR / EN)..." onkeydown="if(event.key==='Enter')sendInput()">
    <button onclick="sendInput()">➤</button>
  </div>
<script>
  const chat = document.getElementById('chat');
  const audio = new Audio();
  let currentLang = 'fr-FR';

  function toggleLang() {
    currentLang = (currentLang === 'fr-FR') ? 'en-GB' : 'fr-FR';
    document.getElementById('langBtn').textContent = (currentLang === 'fr-FR') ? '🌐 FR' : '🌐 EN';
  }

  function addMsg(cls, text) {
    const d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.textContent = text;
    chat.appendChild(d);
    chat.scrollTop = chat.scrollHeight;
  }

  async function sendInput() {
    const inp = document.getElementById('inp');
    if (!inp.value.trim()) return;
    const txt = inp.value;
    inp.value = '';
    await sendText(txt);
  }

  async function sendText(txt) {
    addMsg('user', txt);
    try {
      const r = await fetch('/chat', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({message: txt, lang_hint: currentLang})
      });
      const data = await r.json();
      addMsg('jarvis', data.reply);
      if (data.audio_url) { audio.src = data.audio_url; audio.play(); }
      if (data.action_url) { window.location.href = data.action_url; }
    } catch(e) {
      addMsg('jarvis', 'NETWORK ERROR');
    }
  }

  async function triggerIncomingCall() {
    const banner = document.getElementById('callBanner');
    banner.style.display = 'block';
    const r = await fetch('/incoming-call');
    const data = await r.json();
    audio.src = data.audio_url;
    audio.play();
    setTimeout(() => { banner.style.display = 'none'; }, 5000);
  }

  function startVoice() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) return alert("Reconnaissance vocale non supportée sur ce navigateur.");
    const rec = new SpeechRec();
    rec.lang = currentLang;
    rec.onresult = (e) => sendText(e.results[0][0].transcript);
    rec.start();
  }
</script>
</body>
</html>"""
