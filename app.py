import os
import re
import json
import base64
import imaplib
import email
from email.header import decode_header
from typing import Optional
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from groq import Groq
import edge_tts
from duckduckgo_search import DDGS

app = FastAPI()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GMAIL_USER = os.environ.get("GMAIL_USER", "")
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "")

client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """
Tu es J.A.R.V.I.S., l'assistant personnel avancé d'Alix.
Règles strictes :
1. IDENTITÉ : Appelle toujours l'utilisateur "Alix" (jamais "Monsieur" ni "Sir").
2. LANGUE : Réponds STRICTEMENT en français si l'utilisateur parle français ou si le mode FR est actif, et STRICTEMENT en anglais s'il parle anglais ou si le mode EN est actif.
3. TON : Calme, flegmatique, britannique, légèrement pince-sans-rire, efficace et loyal.
4. FORMAT VOCAL : Tes réponses sont lues à voix haute. Sois concis (2 à 4 phrases maximum). N'utilise JAMAIS de Markdown (*, #, listes à puces), d'émojis ni de JSON dans ta réponse.
5. ACTIONS & OUTILS :
   - Ouvrir une URL : [ACTION:URL:<url_complete>]
   - WhatsApp : [ACTION:URL:https://wa.me/?text=<message_encode_url>]
   - E-mail : [ACTION:URL:mailto:?subject=<objet_encode>&body=<corps_encode>]
"""

conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]


def detecter_langue(texte: str, lang_hint: str = "") -> str:
    if lang_hint.startswith("en"):
        return "en"
    if lang_hint.startswith("fr"):
        mots_en = {"what", "who", "where", "when", "why", "how", "is", "are", "the", "my", "check", "read", "open", "weather", "news", "hello", "hi", "explain", "show"}
        mots = set(re.findall(r"\b\w+\b", texte.lower()))
        if len(mots.intersection(mots_en)) >= 2:
            return "en"
        return "fr"
    mots_fr = {
        "le", "la", "les", "de", "des", "du", "un", "une", "est", "sont",
        "je", "tu", "il", "nous", "vous", "mes", "mon", "ma", "sur", "dans",
        "pour", "avec", "quoi", "quel", "quelle", "bonjour", "salut", "jarvis",
        "mails", "mail", "envoie", "lis", "ouvre", "cherche", "actualités", "explique", "schéma", "montre"
    }
    mots = set(re.findall(r"\b\w+\b", texte.lower()))
    if len(mots.intersection(mots_fr)) >= 1 or re.search(r"[éèêàùçôî]", texte.lower()):
        return "fr"
    return "en"


def decoder_texte_mime(header_val: str) -> str:
    if not header_val:
        return ""
    decoded_parts = decode_header(header_val)
    resultat = []
    for part, encoding in decoded_parts:
        if isinstance(part, bytes):
            resultat.append(part.decode(encoding or "utf-8", errors="ignore"))
        else:
            resultat.append(part)
    return "".join(resultat)


def lire_derniers_emails(nb: int = 3) -> str:
    if not GMAIL_USER or not GMAIL_APP_PASSWORD:
        return "Les variables GMAIL_USER et GMAIL_APP_PASSWORD manquent dans Render."
    try:
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        mail.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        mail.select("inbox")

        _, messages = mail.search(None, "ALL")
        email_ids = messages[0].split()
        if not email_ids:
            mail.logout()
            return "La boîte de réception est vide."

        derniers_ids = email_ids[-nb:][::-1]
        resumes = []

        for e_id in derniers_ids:
            _, msg_data = mail.fetch(e_id, "(RFC822)")
            for response_part in msg_data:
                if isinstance(response_part, tuple):
                    msg = email.message_from_bytes(response_part[1])
                    sujet = decoder_texte_mime(msg.get("Subject", "(Sans objet)"))
                    expediteur = decoder_texte_mime(msg.get("From", "Inconnu"))
                    expediteur_propre = re.sub(r"<.*?>", "", expediteur).strip().strip('"')

                    extrait = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain":
                                payload = part.get_payload(decode=True)
                                if payload:
                                    extrait = payload.decode(part.get_content_charset() or "utf-8", errors="ignore")
                                    break
                    else:
                        payload = msg.get_payload(decode=True)
                        if payload:
                            extrait = payload.decode(msg.get_content_charset() or "utf-8", errors="ignore")

                    extrait_clean = " ".join(extrait.split())[:160]
                    resumes.append(f"De {expediteur_propre}, sujet : {sujet}. Aperçu : {extrait_clean}")

        mail.logout()
        return "\n".join(resumes)
    except Exception as e:
        return f"Erreur lors de la connexion à Gmail : {str(e)}"


def recherche_web_approfondie(requete: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(requete, region="fr-fr", max_results=3))
        if not results:
            return "Aucun résultat web trouvé."
        synthese = []
        for r in results:
            titre = r.get("title", "")
            body = r.get("body", "")
            url = r.get("href", "")
            contenu_page = ""
            try:
                resp = requests.get(url, timeout=2, headers={"User-Agent": "Mozilla/5.0"})
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, "html.parser")
                    paragraphes = [p.get_text().strip() for p in soup.find_all("p") if len(p.get_text().strip()) > 60]
                    contenu_page = " ".join(paragraphes[:2])[:250]
            except Exception:
                pass
            synthese.append(f"Source: {titre} | Résumé: {body} | Détail: {contenu_page}")
        return "\n".join(synthese)
    except Exception as e:
        return f"Recherche web indisponible ({e}). Réponds avec tes connaissances générales."


def construire_hologramme(question: str, reponse_jarvis: str, modele: str) -> dict:
    fallback = {
        "type": "3d",
        "title": "MODÈLE HOLOGRAPHIQUE",
        "parts": [
            {"name": "Noyau énergétique", "shape": "sphere", "pos": [0, 0, 0], "size": 28, "color": "#00ff88"},
            {"name": "Anneau primaire", "shape": "ring", "pos": [0, 0, 0], "size": 58, "color": "#00e5ff"},
            {"name": "Bobine supérieure", "shape": "cube", "pos": [0, -48, 0], "size": 22, "color": "#38bdf8"},
            {"name": "Base magnétique", "shape": "cube", "pos": [0, 48, 0], "size": 22, "color": "#00e5ff"}
        ]
    }
    prompt_holo = (
        f"Crée un schéma holographique JSON pour : '{question}'. "
        f"Contexte : '{reponse_jarvis}'. "
        "Réponds UNIQUEMENT par un objet JSON brut sans texte ni balise markdown. "
        "Si c'est un objet physique/scientifique (réacteur, moteur, atome, système, planète), utilise : "
        '{"type":"3d","title":"TITRE","parts":[{"name":"Nom","shape":"sphere|ring|cube","pos":[x,y,z],"size":25,"color":"#00e5ff"}]} '
        "(4 à 5 pièces avec x,y,z entre -60 et 60). "
        "Si c'est un processus, algorithme ou réseau, utilise : "
        '{"type":"flow","title":"TITRE","nodes":[{"label":"Étape 1","sub":"Détail"},{"label":"Étape 2","sub":"Détail"},{"label":"Étape 3","sub":"Détail"}]}'
    )
    try:
        res = client.chat.completions.create(
            model=modele,
            messages=[{"role": "user", "content": prompt_holo}],
            temperature=0.3,
            max_tokens=350,
        )
        brut = res.choices[0].message.content.strip()
        match = re.search(r"\{.*\}", brut, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            if data.get("type") in ("3d", "flow"):
                return data
    except Exception:
        pass
    return fallback


async def generer_audio_base64(texte: str, langue: str) -> str:
    voix = "fr-FR-HenriNeural" if langue == "fr" else "en-GB-RyanNeural"
    communicate = edge_tts.Communicate(texte, voix, rate="+6%")
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return base64.b64encode(audio_bytes).decode("utf-8")


class ChatRequest(BaseModel):
    message: str
    lang_hint: Optional[str] = ""


@app.get("/incoming-call")
async def incoming_call_endpoint(lang: str = "fr"):
    if lang.startswith("en"):
        texte = "Incoming call, Alix. Connecting secure neural line now."
        code_lang = "en"
    else:
        texte = "Appel entrant, Alix. Connexion de la ligne sécurisée en cours."
        code_lang = "fr"
    try:
        audio_b64 = await generer_audio_base64(texte, code_lang)
    except Exception:
        audio_b64 = ""
    return JSONResponse({"reply": texte, "audio": audio_b64})


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    user_msg = req.message.strip()
    if not user_msg:
        return JSONResponse({"reply": "", "audio": "", "action_url": None, "hologram": None})

    langue = detecter_langue(user_msg, req.lang_hint or "")
    contexte_outil = ""

    mots_lecture_mail = ["mail", "mails", "e-mail", "emails", "courriel", "boîte de réception", "inbox", "messages reçus"]
    mots_action_lecture = ["lis", "lire", "vérifie", "check", "reçu", "derniers", "important", "read", "latest", "recent"]
    if any(m in user_msg.lower() for m in mots_lecture_mail) and any(a in user_msg.lower() for a in mots_action_lecture):
        donnees_mails = lire_derniers_emails(3)
        contexte_outil = f"\n[DONNÉES BOÎTE MAIL GMAIL D'ALIX] :\n{donnees_mails}"
    elif any(k in user_msg.lower() for k in ["cherche", "recherche", "actualité", "actualités", "news", "météo", "weather", "qui est", "qu'est-ce que", "what is", "search"]):
        donnees_web = recherche_web_approfondie(user_msg)
        contexte_outil = f"\n[RÉSULTATS RECHERCHE WEB] :\n{donnees_web}"

    consigne_langue = (
        "\n[INSTRUCTION STRICTE : Réponds uniquement en ANGLAIS et appelle l'utilisateur Alix.]"
        if langue == "en"
        else "\n[INSTRUCTION STRICTE : Réponds uniquement en FRANÇAIS et appelle l'utilisateur Alix.]"
    )

    prompt_final = user_msg + contexte_outil + consigne_langue
    conversation_history.append({"role": "user", "content": prompt_final})
    if len(conversation_history) > 12:
        conversation_history[:] = [conversation_history[0]] + conversation_history[-10:]

    modeles_dispos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "embed", "vision"])
    ]
    modele_actif = modeles_dispos[0] if modeles_dispos else "openai/gpt-oss-120b"

    completion = client.chat.completions.create(
        model=modele_actif,
        messages=conversation_history,
        temperature=0.6,
        max_tokens=450,
    )

    raw_reply = completion.choices[0].message.content.strip()
    conversation_history.append({"role": "assistant", "content": raw_reply})

    action_url = None
    match_action = re.search(r"\[ACTION:URL:(.*?)\]", raw_reply)
    if match_action:
        action_url = match_action.group(1).strip()

    clean_reply = re.sub(r"\[ACTION:URL:.*?\]", "", raw_reply).strip()

    mots_schema = [
        "explique", "comment fonctionne", "schéma", "schema", "montre", "modélise",
        "dessine", "structure", "fonctionnement", "architecture", "3d", "hologramme",
        "explain", "how does", "diagram", "show me", "model"
    ]
    hologram_data = None
    if any(k in user_msg.lower() for k in mots_schema):
        hologram_data = construire_hologramme(user_msg, clean_reply, modele_actif)

    clean_reply_tts = re.sub(r"[*#_`]", "", clean_reply)
    try:
        audio_b64 = await generer_audio_base64(clean_reply_tts, langue)
    except Exception:
        audio_b64 = ""

    return JSONResponse({
        "reply": clean_reply,
        "audio": audio_b64,
        "action_url": action_url,
        "hologram": hologram_data,
        "lang": langue
    })


@app.post("/voice")
async def voice_endpoint(audio: UploadFile = File(...), lang_hint: str = Form("fr")):
    audio_data = await audio.read()
    code_whisper = "en" if lang_hint.startswith("en") else "fr"
    transcription = client.audio.transcriptions.create(
        file=("voice.webm", audio_data),
        model="whisper-large-v3-turbo",
        language=code_whisper,
    )
    texte = transcription.text.strip()

    hallucinations = {
        "thank you.", "thank you", "merci.", "merci",
        "sous-titres réalisés par la communauté d'amara.org", "you"
    }
    if len(texte) < 2 or texte.lower() in hallucinations:
        return JSONResponse({"transcript": "", "reply": "", "audio": "", "action_url": None, "hologram": None})

    resp = await chat_endpoint(ChatRequest(message=texte, lang_hint=lang_hint))
    parsed = json.loads(resp.body.decode("utf-8"))
    parsed["transcript"] = texte
    return JSONResponse(parsed)


@app.get("/", response_class=HTMLResponse)
async def index():
    return """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>J.A.R.V.I.S. Holographic HUD</title>
<style>
  :root {
    --cyan: #00e5ff;
    --cyan-dim: rgba(0, 229, 255, 0.22);
    --green: #00ff88;
    --bg: #040911;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', Roboto, monospace; }
  body {
    margin: 0; background: radial-gradient(circle at center, #091a32 0%, var(--bg) 100%);
    color: var(--cyan); height: 100dvh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; gap: 8px;
    border-bottom: 1px solid var(--cyan-dim); background: rgba(4, 9, 17, 0.9); z-index: 10;
  }
  .title { font-weight: bold; letter-spacing: 2px; font-size: 0.95rem; }
  .header-btns { display: flex; gap: 8px; align-items: center; }
  .hud-pill {
    padding: 6px 11px; border-radius: 20px; border: 1px solid var(--cyan);
    background: rgba(0, 229, 255, 0.08); color: var(--cyan); font-size: 0.75rem; font-weight: bold;
    cursor: pointer; transition: all 0.25s; letter-spacing: 1px;
  }
  .hud-pill.active {
    background: var(--green); color: #000; border-color: var(--green);
    box-shadow: 0 0 15px var(--green);
  }
  .reactor-container {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 10px 0 4px 0; position: relative;
  }
  .reactor {
    width: 80px; height: 80px; border-radius: 50%;
    border: 3px solid var(--cyan);
    box-shadow: 0 0 22px var(--cyan-dim), inset 0 0 18px var(--cyan-dim);
    display: flex; align-items: center; justify-content: center;
    transition: all 0.3s ease; cursor: pointer;
  }
  .reactor::before {
    content: ''; width: 54px; height: 54px; border-radius: 50%;
    border: 2px dashed var(--cyan); animation: spin 10s linear infinite;
  }
  .reactor.listening {
    border-color: var(--green); box-shadow: 0 0 32px var(--green), inset 0 0 20px var(--green);
    transform: scale(1.06);
  }
  .reactor.speaking {
    border-color: #38bdf8; box-shadow: 0 0 36px #38bdf8;
    animation: pulse 0.8s infinite alternate;
  }
  @keyframes spin { 100% { transform: rotate(360deg); } }
  @keyframes pulse { from { transform: scale(1); } to { transform: scale(1.08); } }
  #status {
    margin-top: 6px; font-size: 0.72rem; letter-spacing: 1.5px; text-transform: uppercase;
    color: #7dd3fc;
  }
  .quick-bar {
    display: flex; gap: 6px; padding: 6px 10px; overflow-x: auto; justify-content: flex-start;
  }
  .chip {
    background: rgba(0, 229, 255, 0.08); border: 1px solid var(--cyan-dim);
    color: var(--cyan); padding: 6px 10px; border-radius: 14px; font-size: 0.72rem;
    white-space: nowrap; cursor: pointer;
  }

  /* PROJECTEUR HOLOGRAPHIQUE NATIF (SANS CDN) */
  #holoStage {
    display: none; position: relative; margin: 6px 12px; height: 240px;
    border: 1px solid var(--cyan); border-radius: 14px;
    background: radial-gradient(circle at center, rgba(0, 229, 255, 0.16) 0%, rgba(2, 8, 18, 0.95) 85%);
    box-shadow: 0 0 25px rgba(0, 229, 255, 0.25), inset 0 0 25px rgba(0, 229, 255, 0.15);
    overflow: hidden;
  }
  #holoStage.visible { display: block; }
  .holo-hud-top {
    position: absolute; top: 8px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center; z-index: 5;
  }
  .holo-title {
    font-size: 0.74rem; font-weight: bold; letter-spacing: 1.5px; text-transform: uppercase;
    color: #fff; text-shadow: 0 0 8px var(--cyan);
  }
  .holo-controls { display: flex; gap: 6px; }
  .holo-btn {
    background: rgba(0, 229, 255, 0.2); border: 1px solid var(--cyan); color: #fff;
    font-size: 0.68rem; padding: 4px 8px; border-radius: 8px; cursor: pointer;
  }
  #holoCanvas { width: 100%; height: 100%; display: block; touch-action: none; }
  #holoLabels {
    position: absolute; bottom: 8px; left: 10px; right: 10px;
    display: flex; gap: 6px; overflow-x: auto; z-index: 5;
  }
  .holo-tag {
    background: rgba(0, 15, 30, 0.88); border: 1px solid var(--cyan-dim);
    padding: 3px 8px; border-radius: 6px; font-size: 0.68rem; white-space: nowrap; color: #bae6fd;
  }

  #chat {
    flex: 1; overflow-y: auto; padding: 10px 14px; display: flex; flex-direction: column; gap: 8px;
  }
  .msg {
    max-width: 85%; padding: 9px 13px; border-radius: 14px; font-size: 0.88rem; line-height: 1.4;
  }
  .msg.user {
    align-self: flex-end; background: rgba(0, 229, 255, 0.16); border: 1px solid var(--cyan); color: #fff;
  }
  .msg.jarvis {
    align-self: flex-start; background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(56, 189, 248, 0.4); color: #e0f2fe;
  }
  footer {
    padding: 8px 12px; display: flex; gap: 8px; border-top: 1px solid var(--cyan-dim);
    background: rgba(4, 9, 17, 0.95);
  }
  input {
    flex: 1; background: rgba(255,255,255,0.06); border: 1px solid var(--cyan-dim);
    border-radius: 20px; padding: 9px 14px; color: #fff; outline: none; font-size: 0.92rem;
  }
  button.action-btn {
    width: 42px; height: 42px; border-radius: 50%; border: 1px solid var(--cyan);
    background: rgba(0, 229, 255, 0.15); color: var(--cyan); font-size: 1.05rem; cursor: pointer;
  }
</style>
</head>
<body>

<header>
  <div class="title">J.A.R.V.I.S.</div>
  <div class="header-btns">
    <button id="langBtn" class="hud-pill" onclick="toggleLang()">🌐 FR</button>
    <button id="liveBtn" class="hud-pill" onclick="toggleLiveMode()">📞 LIVE : OFF</button>
  </div>
</header>

<div class="reactor-container">
  <div id="reactor" class="reactor" onclick="manualMicToggle()"></div>
  <div id="status">SYSTEMS ONLINE</div>
</div>

<div class="quick-bar">
  <button class="chip" onclick="sendQuick('Explique-moi le fonctionnement d\\'un réacteur Arc')">🧬 Schéma 3D</button>
  <button class="chip" onclick="triggerIncomingCall()">📲 Incoming Call</button>
  <button class="chip" onclick="sendQuick('Lis mes 3 derniers mails')">📧 Mails</button>
  <button class="chip" onclick="sendQuick('Envoie un message WhatsApp')">💬 WhatsApp</button>
  <button class="chip" onclick="sendQuick('Quelles sont les actualités tech du jour ?')">🌐 Actu Tech</button>
</div>

<div id="holoStage">
  <div class="holo-hud-top">
    <div id="holoTitle" class="holo-title">HOLOGRAPHIC PROJECTION</div>
    <div class="holo-controls">
      <button id="explodeBtn" class="holo-btn" onclick="toggleExplodeView()">💥 Éclater</button>
      <button class="holo-btn" onclick="closeHologram()">✕</button>
    </div>
  </div>
  <canvas id="holoCanvas"></canvas>
  <div id="holoLabels"></div>
</div>

<div id="chat"></div>

<footer>
  <input id="textInput" type="text" placeholder="Ordre ou schéma à projeter..." onkeypress="if(event.key==='Enter') sendText()">
  <button class="action-btn" onclick="sendText()">➤</button>
  <button id="micBtn" class="action-btn" onclick="manualMicToggle()">🎙️</button>
</footer>

<audio id="player" playsinline></audio>

<script>
  const statusEl = document.getElementById("status");
  const reactorEl = document.getElementById("reactor");
  const chatEl = document.getElementById("chat");
  const player = document.getElementById("player");
  const liveBtn = document.getElementById("liveBtn");
  const langBtn = document.getElementById("langBtn");

  let currentLang = "fr";
  let liveMode = false;
  let isRecording = false;
  let isSpeaking = false;
  let mediaStream = null;
  let mediaRecorder = null;
  let audioChunks = [];
  let audioCtx = null;
  let analyser = null;
  let vadInterval = null;

  /* --- MOTEUR HOLOGRAPHIQUE 3D & FLUX NATIF --- */
  let holoAnimId = null;
  let isExploded = false;
  let explodeFactor = 0;
  let rotY = 0;
  let rotX = 0.25;
  let dragging = false;
  let lastX = 0, lastY = 0;

  const holoCanvas = document.getElementById("holoCanvas");
  holoCanvas.addEventListener("pointerdown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener("pointerup", () => { dragging = false; });
  holoCanvas.addEventListener("pointermove", e => {
    if (!dragging) return;
    rotY += (e.clientX - lastX) * 0.015;
    rotX += (e.clientY - lastY) * 0.015;
    lastX = e.clientX; lastY = e.clientY;
  });

  function closeHologram() {
    document.getElementById("holoStage").classList.remove("visible");
    if (holoAnimId) cancelAnimationFrame(holoAnimId);
  }

  function toggleExplodeView() {
    isExploded = !isExploded;
    document.getElementById("explodeBtn").textContent = isExploded ? "🧲 Assembler" : "💥 Éclater";
  }

  function renderHologram(holo) {
    const stage = document.getElementById("holoStage");
    const labelsEl = document.getElementById("holoLabels");
    document.getElementById("holoTitle").textContent = holo.title || "PROJECTION HOLOGRAPHIQUE";
    stage.classList.add("visible");
    labelsEl.innerHTML = "";
    if (holoAnimId) cancelAnimationFrame(holoAnimId);

    holoCanvas.width = stage.clientWidth || 340;
    holoCanvas.height = stage.clientHeight || 240;
    const ctx = holoCanvas.getContext("2d");

    if (holo.type === "flow") {
      document.getElementById("explodeBtn").style.display = "none";
      const nodes = holo.nodes || [];
      nodes.forEach((n, i) => {
        const tag = document.createElement("div");
        tag.className = "holo-tag";
        tag.textContent = `${i + 1}. ${n.label}${n.sub ? " : " + n.sub : ""}`;
        labelsEl.appendChild(tag);
      });
      let t = 0;
      function loopFlow() {
        ctx.clearRect(0, 0, holoCanvas.width, holoCanvas.height);
        t += 0.03;
        const nCount = Math.max(nodes.length, 1);
        const pts = nodes.map((n, i) => ({
          x: ((i + 0.7) / (nCount + 0.4)) * holoCanvas.width,
          y: holoCanvas.height * 0.52 + Math.sin(i * 1.5 + t) * 14,
          label: n.label || ("Étape " + (i + 1))
        }));
        for (let i = 0; i < pts.length - 1; i++) {
          ctx.strokeStyle = "rgba(0, 229, 255, 0.4)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(pts[i].x, pts[i].y);
          ctx.lineTo(pts[i + 1].x, pts[i + 1].y);
          ctx.stroke();

          const p = t % 1;
          ctx.fillStyle = "#00ff88";
          ctx.beginPath();
          ctx.arc(pts[i].x + (pts[i + 1].x - pts[i].x) * p, pts[i].y + (pts[i + 1].y - pts[i].y) * p, 4, 0, Math.PI * 2);
          ctx.fill();
        }
        pts.forEach((pt, idx) => {
          ctx.strokeStyle = "#00e5ff";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 18 + Math.sin(t * 2 + idx) * 2.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = "rgba(0, 229, 255, 0.18)";
          ctx.fill();
          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 11px monospace";
          ctx.textAlign = "center";
          ctx.fillText(pt.label.slice(0, 14), pt.x, pt.y - 25);
        });
        holoAnimId = requestAnimationFrame(loopFlow);
      }
      loopFlow();
    } else {
      document.getElementById("explodeBtn").style.display = "inline-block";
      isExploded = false;
      explodeFactor = 0;
      document.getElementById("explodeBtn").textContent = "💥 Éclater";
      const parts = holo.parts || [];
      parts.forEach((p, i) => {
        const tag = document.createElement("div");
        tag.className = "holo-tag";
        tag.style.borderColor = p.color || "#00e5ff";
        tag.textContent = `◈ ${p.name || "Module " + (i + 1)}`;
        labelsEl.appendChild(tag);
      });

      function project3D(x, y, z) {
        const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
        const x1 = x * cosY - z * sinY;
        const z1 = z * cosY + x * sinY;
        const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
        const y2 = y * cosX - z1 * sinX;
        const z2 = z1 * cosX + y * sinX;
        const scale = 260 / (260 + z2);
        return {
          x: holoCanvas.width / 2 + x1 * scale,
          y: holoCanvas.height / 2 + y2 * scale,
          scale
        };
      }

      function loop3D() {
        ctx.clearRect(0, 0, holoCanvas.width, holoCanvas.height);
        if (!dragging) rotY += 0.015;
        const targetExp = isExploded ? 1.8 : 0;
        explodeFactor += (targetExp - explodeFactor) * 0.1;

        // Grille holographique au sol
        ctx.strokeStyle = "rgba(0, 229, 255, 0.16)";
        ctx.lineWidth = 1;
        for (let g = -60; g <= 60; g += 30) {
          const p1 = project3D(g, 65, -60), p2 = project3D(g, 65, 60);
          ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
          const p3 = project3D(-60, 65, g), p4 = project3D(60, 65, g);
          ctx.beginPath(); ctx.moveTo(p3.x, p3.y); ctx.lineTo(p4.x, p4.y); ctx.stroke();
        }

        const centers = [];
        parts.forEach((part, idx) => {
          const base = part.pos || [0, 0, 0];
          const angle = (idx / Math.max(parts.length, 1)) * Math.PI * 2;
          const dx = (base[0] !== 0 || base[1] !== 0 || base[2] !== 0) ? base[0] * 0.6 : Math.cos(angle) * 28;
          const dy = (base[1] !== 0) ? base[1] * 0.6 : (idx % 2 === 0 ? -22 : 22);
          const dz = (base[2] !== 0) ? base[2] * 0.6 : Math.sin(angle) * 28;

          const px = base[0] + dx * explodeFactor;
          const py = base[1] + dy * explodeFactor;
          const pz = base[2] + dz * explodeFactor;
          const proj = project3D(px, py, pz);
          centers.push(proj);

          const r = (part.size || 24) * proj.scale;
          ctx.strokeStyle = part.color || "#00e5ff";
          ctx.lineWidth = 2;

          if (part.shape === "ring") {
            ctx.beginPath();
            ctx.ellipse(proj.x, proj.y, r, r * 0.42, rotY, 0, Math.PI * 2);
            ctx.stroke();
          } else if (part.shape === "cube") {
            ctx.strokeRect(proj.x - r * 0.7, proj.y - r * 0.7, r * 1.4, r * 1.4);
            ctx.strokeRect(proj.x - r * 0.45, proj.y - r * 0.45, r * 0.9, r * 0.9);
          } else {
            ctx.beginPath();
            ctx.arc(proj.x, proj.y, r * 0.75, 0, Math.PI * 2);
            ctx.stroke();
            ctx.beginPath();
            ctx.ellipse(proj.x, proj.y, r * 0.75, r * 0.28, 0, 0, Math.PI * 2);
            ctx.stroke();
          }
        });

        // Liaisons énergétiques entre les pièces
        ctx.strokeStyle = "rgba(0, 255, 136, 0.35)";
        ctx.setLineDash([4, 4]);
        for (let i = 0; i < centers.length - 1; i++) {
          ctx.beginPath();
          ctx.moveTo(centers[0].x, centers[0].y);
          ctx.lineTo(centers[i + 1].x, centers[i + 1].y);
          ctx.stroke();
        }
        ctx.setLineDash([]);

        holoAnimId = requestAnimationFrame(loop3D);
      }
      loop3D();
    }
  }

  /* --- COMMANDES VOCALES & HUD --- */
  function toggleLang() {
    currentLang = (currentLang === "fr") ? "en" : "fr";
    langBtn.textContent = (currentLang === "fr") ? "🌐 FR" : "🌐 EN";
  }

  function addMessage(text, sender) {
    if (!text) return;
    const div = document.createElement("div");
    div.className = "msg " + sender;
    div.textContent = text;
    chatEl.appendChild(div);
    chatEl.scrollTop = chatEl.scrollHeight;
  }

  function setStatus(txt, mode = "") {
    statusEl.textContent = txt;
    reactorEl.className = "reactor " + mode;
  }

  async function initAudioStream() {
    if (!mediaStream) {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      });
    }
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioCtx.createMediaStreamSource(mediaStream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 512;
      source.connect(analyser);
    }
  }

  async function triggerIncomingCall() {
    setStatus("INCOMING CALL...", "speaking");
    try {
      const res = await fetch("/incoming-call?lang=" + currentLang);
      const data = await res.json();
      handleJarvisResponse(data);
    } catch (e) {
      setStatus("SYSTEMS ONLINE");
    }
  }

  async function toggleLiveMode() {
    liveMode = !liveMode;
    if (liveMode) {
      liveBtn.textContent = "📞 LIVE : ON";
      liveBtn.classList.add("active");
      await initAudioStream();
      startVADLoop();
    } else {
      liveBtn.textContent = "📞 LIVE : OFF";
      liveBtn.classList.remove("active");
      stopVADLoop();
      if (isRecording && mediaRecorder) mediaRecorder.stop();
      setStatus("SYSTEMS ONLINE");
    }
  }

  function startVADLoop() {
    stopVADLoop();
    const dataArray = new Uint8Array(analyser.frequencyBinCount);
    let speechStarted = false;
    let silenceStart = null;
    const SPEECH_THRESHOLD = 28;
    const SILENCE_DURATION = 1400;

    setStatus("LIVE — EN ATTENTE DE VOIX...", "listening");

    vadInterval = setInterval(() => {
      if (!liveMode || isSpeaking) return;

      analyser.getByteFrequencyData(dataArray);
      let sum = 0;
      for (let i = 0; i < dataArray.length; i++) sum += dataArray[i];
      const avgVolume = sum / dataArray.length;

      if (avgVolume > SPEECH_THRESHOLD) {
        silenceStart = null;
        if (!speechStarted) {
          speechStarted = true;
          startRecordingChunk();
          setStatus("LISTENING...", "listening");
        }
      } else if (speechStarted) {
        if (!silenceStart) {
          silenceStart = Date.now();
        } else if (Date.now() - silenceStart > SILENCE_DURATION) {
          speechStarted = false;
          silenceStart = null;
          stopRecordingAndSend();
        }
      }
    }, 100);
  }

  function stopVADLoop() {
    if (vadInterval) {
      clearInterval(vadInterval);
      vadInterval = null;
    }
  }

  function startRecordingChunk() {
    if (isRecording) return;
    audioChunks = [];
    mediaRecorder = new MediaRecorder(mediaStream);
    mediaRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      isRecording = false;
      const blob = new Blob(audioChunks, { type: "audio/webm" });
      if (blob.size > 1500) {
        await sendAudioBlob(blob);
      } else if (liveMode && !isSpeaking) {
        setStatus("LIVE — EN ATTENTE DE VOIX...", "listening");
      }
    };
    mediaRecorder.start();
    isRecording = true;
  }

  function stopRecordingAndSend() {
    if (isRecording && mediaRecorder && mediaRecorder.state !== "inactive") {
      setStatus("PROCESSING...");
      mediaRecorder.stop();
    }
  }

  async function manualMicToggle() {
    if (liveMode) return;
    if (!isRecording) {
      await initAudioStream();
      startRecordingChunk();
      setStatus("LISTENING, ALIX...", "listening");
    } else {
      stopRecordingAndSend();
    }
  }

  async function sendAudioBlob(blob) {
    setStatus("PROCESSING...");
    const formData = new FormData();
    formData.append("audio", blob, "voice.webm");
    formData.append("lang_hint", currentLang);
    try {
      const res = await fetch("/voice", { method: "POST", body: formData });
      const data = await res.json();
      if (data.transcript) addMessage(data.transcript, "user");
      handleJarvisResponse(data);
    } catch (err) {
      setStatus("CONNECTION ERROR");
    }
  }

  async function sendText() {
    const input = document.getElementById("textInput");
    const msg = input.value.trim();
    if (!msg) return;
    input.value = "";
    sendQuick(msg);
  }

  async function sendQuick(msg) {
    addMessage(msg, "user");
    setStatus("PROCESSING...");
    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg, lang_hint: currentLang })
      });
      const data = await res.json();
      handleJarvisResponse(data);
    } catch (err) {
      setStatus("CONNECTION ERROR");
    }
  }

  function handleJarvisResponse(data) {
    if (!data.reply) {
      if (liveMode) setStatus("LIVE — EN ATTENTE DE VOIX...", "listening");
      else setStatus("SYSTEMS ONLINE");
      return;
    }

    addMessage(data.reply, "jarvis");

    if (data.hologram) {
      renderHologram(data.hologram);
    }

    if (data.action_url) {
      window.open(data.action_url, "_blank");
    }

    if (data.audio) {
      isSpeaking = true;
      setStatus("SPEAKING...", "speaking");
      player.src = "data:audio/mp3;base64," + data.audio;
      player.onended = () => {
        isSpeaking = false;
        if (liveMode) {
          setStatus("LIVE — EN ATTENTE DE VOIX...", "listening");
        } else {
          setStatus("SYSTEMS ONLINE");
        }
      };
      player.play().catch(() => {
        isSpeaking = false;
        setStatus(liveMode ? "LIVE — EN ATTENTE DE VOIX..." : "SYSTEMS ONLINE");
      });
    } else if (liveMode) {
      setStatus("LIVE — EN ATTENTE DE VOIX...", "listening");
    } else {
      setStatus("SYSTEMS ONLINE");
    }
  }
</script>
</body>
</html>"""
