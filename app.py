import os
import re
import io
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

try:
    from PIL import Image, ImageFilter, ImageOps
    HAS_PIL = True
except Exception:
    HAS_PIL = False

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
4. FORMAT VOCAL : Tes réponses sont lues à voix haute. Sois clair, pédagogique et structuré (3 à 4 phrases maximum). N'utilise JAMAIS de Markdown (*, #, listes à puces), d'émojis ni de JSON dans ta réponse.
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


def styliser_image_hologramme(img_bytes: bytes) -> Optional[str]:
    if not HAS_PIL:
        return None
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        # Fond blanc pour gérer les PNG/SVG transparents
        fond = Image.new("RGBA", img.size, (255, 255, 255, 255))
        fond.paste(img, (0, 0), img)
        gris = fond.convert("L")
        gris.thumbnail((480, 320))
        pixels = list(gris.getdata())
        if sum(pixels) / max(len(pixels), 1) > 130:
            gris = ImageOps.invert(gris)
        gris = ImageOps.autocontrast(gris, cutoff=2)
        contours = gris.filter(ImageFilter.FIND_EDGES)
        fusion = Image.blend(gris, contours, 0.3)
        holo_colored = ImageOps.colorize(fusion, black="#020812", mid="#0077b6", white="#00f5ff")
        buf = io.BytesIO()
        holo_colored.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return None


def rechercher_image_wikimedia_et_web(mot_cle_en: str, sujet_fr: str) -> tuple[Optional[str], str]:
    """Cherche en priorité un vrai schéma sur Wikimedia Commons (fiable sur Render), puis DDGS."""
    headers = {"User-Agent": "JarvisHUD/1.0 (contact@jarvis-hud.local)"}

    # 1. API Wikimedia Commons (schémas techniques & scientifiques libres)
    for query in [f"{mot_cle_en} diagram", f"{mot_cle_en} schematic", mot_cle_en, sujet_fr]:
        try:
            params = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap|drawing {query}",
                "gsrnamespace": 6,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 520,
            }
            r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=headers, timeout=4)
            if r.status_code == 200:
                pages = r.json().get("query", {}).get("pages", {})
                for page in pages.values():
                    ii = page.get("imageinfo", [{}])[0]
                    thumb_url = ii.get("thumburl") or ii.get("url")
                    if not thumb_url:
                        continue
                    img_resp = requests.get(thumb_url, headers=headers, timeout=4)
                    if img_resp.status_code == 200 and len(img_resp.content) > 1000:
                        titre = page.get("title", "").replace("File:", "").rsplit(".", 1)[0][:45]
                        b64_holo = styliser_image_hologramme(img_resp.content)
                        return (b64_holo or thumb_url), (titre or sujet_fr.upper())
        except Exception:
            continue

    # 2. Secours via DuckDuckGo Images
    try:
        with DDGS() as ddgs:
            results = list(ddgs.images(f"{mot_cle_en} diagram", max_results=4))
        for res in results:
            url_img = res.get("image")
            if not url_img:
                continue
            try:
                img_resp = requests.get(url_img, headers=headers, timeout=3)
                if img_resp.status_code == 200 and len(img_resp.content) > 1000:
                    b64_holo = styliser_image_hologramme(img_resp.content)
                    return (b64_holo or url_img), (res.get("title") or sujet_fr)[:45]
            except Exception:
                continue
    except Exception:
        pass

    return None, ""


def construire_hologramme_pedagogique(question: str, reponse_jarvis: str, modele: str) -> dict:
    sujet_propre = re.sub(
        r"^(explique[- ]moi|comment fonctionne|schématise|montre[- ]moi|modélise|dessine|explain|how does|show me|diagram)\s*(le fonctionnement d['’]|la structure d['’]|un |une |le |la |les |des |the |a |an )?",
        "",
        question.strip(),
        flags=re.IGNORECASE,
    ).strip(" ?.!:")
    if len(sujet_propre) < 3:
        sujet_propre = question.strip()

    prompt_holo = (
        f"Conçois un support pédagogique holographique interactif pour expliquer : '{sujet_propre}'. "
        f"Contexte vocal : '{reponse_jarvis}'. "
        "Réponds UNIQUEMENT par un objet JSON valide sans texte autour, avec exactement ces clés :\n"
        "1. \"english_query\": traduction anglaise courte (2-3 mots) pour trouver un schéma sur Wikimedia (ex: 'jet engine', 'human heart', 'nuclear reactor').\n"
        "2. \"title\": titre court en majuscules.\n"
        "3. \"steps\": liste de 4 étapes chronologiques d'explication : "
        "[{\"step\":1,\"title\":\"Titre étape\",\"detail\":\"Explication claire et concrète en 1 phrase\",\"active_part\":0}, ...]\n"
        "4. \"parts\": 4 pièces 3D correspondant aux étapes : "
        "[{\"name\":\"Nom pièce\",\"shape\":\"cylinder|ring|sphere|cube|pyramid\",\"pos\":[-45,0,0],\"size\":24,\"color\":\"#00e5ff\"}, ...]\n"
        "5. \"svg_elements\": un schéma vectoriel 2D explicatif (coordonnées dans un cadre 320x170) composé de 4 à 6 formes/flèches avec légendes : "
        "[{\"kind\":\"box|circle|arrow\",\"x\":40,\"y\":85,\"w\":60,\"h\":36,\"x2\":120,\"y2\":85,\"label\":\"Entrée\",\"color\":\"#00e5ff\"}]"
    )

    data = {}
    try:
        res = client.chat.completions.create(
            model=modele,
            messages=[{"role": "user", "content": prompt_holo}],
            temperature=0.35,
            max_tokens=750,
        )
        brut = res.choices[0].message.content.strip()
        match = re.search(r"\{.*\}", brut, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
    except Exception:
        data = {}

    mot_cle_en = str(data.get("english_query", sujet_propre)).strip()
    web_img_data, web_img_title = rechercher_image_wikimedia_et_web(mot_cle_en, sujet_propre)

    fallback_steps = [
        {"step": 1, "title": "1. Entrée / Amorçage", "detail": "Admission des éléments ou données initiales dans le système.", "active_part": 0},
        {"step": 2, "title": "2. Transformation", "detail": "Compression, réaction ou traitement au cœur du mécanisme.", "active_part": 1},
        {"step": 3, "title": "3. Régulation", "detail": "Contrôle thermique, magnétique ou logique du flux.", "active_part": 2},
        {"step": 4, "title": "4. Restitution", "detail": "Extraction de l'énergie ou du résultat final.", "active_part": 3},
    ]
    fallback_parts = [
        {"name": "Admission", "shape": "cylinder", "pos": [-50, 0, 0], "size": 22, "color": "#00e5ff"},
        {"name": "Cœur actif", "shape": "sphere", "pos": [-12, 0, 0], "size": 25, "color": "#00ff88"},
        {"name": "Régulateur", "shape": "ring", "pos": [20, 0, 0], "size": 44, "color": "#38bdf8"},
        {"name": "Éjection", "shape": "pyramid", "pos": [55, 0, 0], "size": 22, "color": "#00e5ff"},
    ]
    fallback_svg = [
        {"kind": "box", "x": 15, "y": 65, "w": 65, "h": 40, "label": "1. Entrée", "color": "#00e5ff"},
        {"kind": "arrow", "x": 80, "y": 85, "x2": 115, "y2": 85, "label": "", "color": "#00ff88"},
        {"kind": "circle", "x": 145, "y": 85, "w": 52, "h": 52, "label": "2. Cœur", "color": "#00ff88"},
        {"kind": "arrow", "x": 173, "y": 85, "x2": 210, "y2": 85, "label": "", "color": "#00ff88"},
        {"kind": "box", "x": 215, "y": 65, "w": 85, "h": 40, "label": "3. Sortie", "color": "#38bdf8"},
    ]

    return {
        "title": str(data.get("title", sujet_propre)).upper()[:34],
        "steps": data.get("steps") if isinstance(data.get("steps"), list) and len(data["steps"]) >= 2 else fallback_steps,
        "parts": data.get("parts") if isinstance(data.get("parts"), list) and len(data["parts"]) >= 2 else fallback_parts,
        "svg_elements": data.get("svg_elements") if isinstance(data.get("svg_elements"), list) and len(data["svg_elements"]) >= 2 else fallback_svg,
        "web_image": web_img_data,
        "web_caption": web_img_title or sujet_propre.upper(),
    }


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
        hologram_data = construire_hologramme_pedagogique(user_msg, clean_reply, modele_actif)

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
    padding: 9px 14px; display: flex; justify-content: space-between; align-items: center; gap: 8px;
    border-bottom: 1px solid var(--cyan-dim); background: rgba(4, 9, 17, 0.9); z-index: 10;
  }
  .title { font-weight: bold; letter-spacing: 2px; font-size: 0.95rem; }
  .header-btns { display: flex; gap: 8px; align-items: center; }
  .hud-pill {
    padding: 5px 10px; border-radius: 20px; border: 1px solid var(--cyan);
    background: rgba(0, 229, 255, 0.08); color: var(--cyan); font-size: 0.74rem; font-weight: bold;
    cursor: pointer; transition: all 0.25s; letter-spacing: 1px;
  }
  .hud-pill.active {
    background: var(--green); color: #000; border-color: var(--green);
    box-shadow: 0 0 15px var(--green);
  }
  .reactor-container {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 6px 0 2px 0; position: relative;
  }
  .reactor {
    width: 64px; height: 64px; border-radius: 50%;
    border: 3px solid var(--cyan);
    box-shadow: 0 0 22px var(--cyan-dim), inset 0 0 18px var(--cyan-dim);
    display: flex; align-items: center; justify-content: center;
    transition: all 0.3s ease; cursor: pointer;
  }
  .reactor::before {
    content: ''; width: 42px; height: 42px; border-radius: 50%;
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
    margin-top: 4px; font-size: 0.68rem; letter-spacing: 1.5px; text-transform: uppercase;
    color: #7dd3fc;
  }
  .quick-bar {
    display: flex; gap: 6px; padding: 5px 10px; overflow-x: auto; justify-content: flex-start;
  }
  .chip {
    background: rgba(0, 229, 255, 0.08); border: 1px solid var(--cyan-dim);
    color: var(--cyan); padding: 5px 10px; border-radius: 14px; font-size: 0.72rem;
    white-space: nowrap; cursor: pointer;
  }

  /* PROJECTEUR PÉDAGOGIQUE ÉVOLUTIF (SCHÉMA SVG + IMAGE WEB + 3D + ÉTAPES SYNCHRONISÉES) */
  #holoStage {
    display: none; position: relative; margin: 5px 10px; height: 325px;
    border: 1px solid var(--cyan); border-radius: 14px;
    background: radial-gradient(circle at center, rgba(0, 229, 255, 0.15) 0%, rgba(2, 8, 18, 0.97) 85%);
    box-shadow: 0 0 25px rgba(0, 229, 255, 0.25), inset 0 0 25px rgba(0, 229, 255, 0.15);
    overflow: hidden;
  }
  #holoStage.visible { display: flex; flex-direction: column; }
  .holo-hud-top {
    padding: 6px 10px; display: flex; justify-content: space-between; align-items: center;
    border-bottom: 1px solid rgba(0, 229, 255, 0.22); background: rgba(0, 12, 24, 0.82); z-index: 5;
  }
  .holo-title {
    font-size: 0.72rem; font-weight: bold; letter-spacing: 1px; text-transform: uppercase;
    color: #fff; text-shadow: 0 0 8px var(--cyan); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .holo-controls { display: flex; gap: 4px; flex-shrink: 0; }
  .holo-btn {
    background: rgba(0, 229, 255, 0.14); border: 1px solid var(--cyan); color: #fff;
    font-size: 0.65rem; padding: 3px 7px; border-radius: 7px; cursor: pointer;
  }
  .holo-btn.active { background: var(--cyan); color: #000; font-weight: bold; }
  .holo-body { flex: 1; position: relative; width: 100%; overflow: hidden; display: flex; align-items: center; justify-content: center; }
  #holoCanvas { width: 100%; height: 100%; display: block; touch-action: none; }
  #holoSvgContainer { width: 100%; height: 100%; display: none; align-items: center; justify-content: center; padding: 4px; }
  #holoWebView {
    display: none; width: 100%; height: 100%; align-items: center; justify-content: center;
    flex-direction: column; padding: 6px;
  }
  #holoWebImg {
    max-width: 96%; max-height: 82%; border: 1px solid rgba(0, 229, 255, 0.45);
    border-radius: 8px; box-shadow: 0 0 18px rgba(0, 229, 255, 0.35);
  }
  #holoWebCaption {
    margin-top: 4px; font-size: 0.63rem; color: #7dd3fc; letter-spacing: 1px; text-transform: uppercase;
  }

  /* BARRE D'ÉVOLUTION PAS-À-PAS POUR COMPRENDRE */
  .step-box {
    padding: 7px 10px; border-top: 1px solid rgba(0, 229, 255, 0.25);
    background: rgba(0, 14, 28, 0.92); display: flex; flex-direction: column; gap: 5px;
  }
  .step-header {
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
  }
  .step-badge {
    font-size: 0.72rem; font-weight: bold; color: var(--green);
  }
  .step-nav { display: flex; gap: 5px; }
  .step-nav button {
    background: rgba(0, 255, 136, 0.14); border: 1px solid var(--green); color: var(--green);
    font-size: 0.68rem; padding: 2px 8px; border-radius: 6px; cursor: pointer; font-weight: bold;
  }
  #stepDetail {
    font-size: 0.76rem; color: #e0f2fe; line-height: 1.3;
  }
  .step-dots {
    display: flex; gap: 4px;
  }
  .step-dot {
    flex: 1; height: 3px; border-radius: 2px; background: rgba(0, 229, 255, 0.2); transition: background 0.3s;
  }
  .step-dot.active { background: var(--green); box-shadow: 0 0 8px var(--green); }

  #chat {
    flex: 1; overflow-y: auto; padding: 8px 12px; display: flex; flex-direction: column; gap: 8px;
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
  <button class="chip" onclick="sendQuick('Explique-moi le fonctionnement d\\'un turboréacteur')">🧬 Schéma 3D</button>
  <button class="chip" onclick="triggerIncomingCall()">📲 Incoming Call</button>
  <button class="chip" onclick="sendQuick('Lis mes 3 derniers mails')">📧 Mails</button>
  <button class="chip" onclick="sendQuick('Envoie un message WhatsApp')">💬 WhatsApp</button>
  <button class="chip" onclick="sendQuick('Quelles sont les actualités tech du jour ?')">🌐 Actu Tech</button>
</div>

<div id="holoStage">
  <div class="holo-hud-top">
    <div id="holoTitle" class="holo-title">HOLOGRAPHIC PROJECTION</div>
    <div class="holo-controls">
      <button id="tabSvgBtn" class="holo-btn active" onclick="switchHoloTab('svg')">📊 Schéma</button>
      <button id="tab3dBtn" class="holo-btn" onclick="switchHoloTab('3d')">🧊 3D</button>
      <button id="tabWebBtn" class="holo-btn" onclick="switchHoloTab('web')">🖼️ Image</button>
      <button id="explodeBtn" class="holo-btn" onclick="toggleExplodeView()">💥</button>
      <button class="holo-btn" onclick="closeHologram()">✕</button>
    </div>
  </div>
  <div class="holo-body">
    <div id="holoSvgContainer"></div>
    <canvas id="holoCanvas"></canvas>
    <div id="holoWebView">
      <img id="holoWebImg" src="" alt="Holographic Diagram">
      <div id="holoWebCaption"></div>
    </div>
  </div>
  <div class="step-box">
    <div class="step-header">
      <div id="stepTitle" class="step-badge">Étape 1</div>
      <div class="step-nav">
        <button onclick="changeStep(-1)">◀</button>
        <button onclick="changeStep(1)">▶</button>
      </div>
    </div>
    <div id="stepDetail">Analyse en cours...</div>
    <div id="stepDots" class="step-dots"></div>
  </div>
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

  /* --- MOTEUR PÉDAGOGIQUE ÉVOLUTIF (SCHÉMA SVG + 3D + IMAGE WEB + ÉTAPES) --- */
  let currentHolo = null;
  let activeHoloTab = "svg";
  let currentStepIdx = 0;
  let stepAutoTimer = null;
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
    if (stepAutoTimer) clearInterval(stepAutoTimer);
  }

  function toggleExplodeView() {
    isExploded = !isExploded;
    document.getElementById("explodeBtn").classList.toggle("active", isExploded);
  }

  function changeStep(delta) {
    if (!currentHolo || !currentHolo.steps || !currentHolo.steps.length) return;
    if (stepAutoTimer) { clearInterval(stepAutoTimer); stepAutoTimer = null; }
    const total = currentHolo.steps.length;
    currentStepIdx = (currentStepIdx + delta + total) % total;
    updateStepUI();
  }

  function updateStepUI() {
    if (!currentHolo || !currentHolo.steps || !currentHolo.steps.length) return;
    const steps = currentHolo.steps;
    const step = steps[currentStepIdx];
    document.getElementById("stepTitle").textContent = `${step.title} (${currentStepIdx + 1}/${steps.length})`;
    document.getElementById("stepDetail").textContent = step.detail || "";

    const dotsEl = document.getElementById("stepDots");
    dotsEl.innerHTML = "";
    steps.forEach((_, idx) => {
      const d = document.createElement("div");
      d.className = "step-dot" + (idx <= currentStepIdx ? " active" : "");
      dotsEl.appendChild(d);
    });

    if (activeHoloTab === "svg") {
      renderInteractiveSVG();
    }
  }

  function renderHologram(holo) {
    currentHolo = holo;
    currentStepIdx = 0;
    const stage = document.getElementById("holoStage");
    document.getElementById("holoTitle").textContent = holo.title || "PROJECTION HOLOGRAPHIQUE";
    stage.classList.add("visible");

    const webBtn = document.getElementById("tabWebBtn");
    if (holo.web_image) {
      webBtn.style.display = "inline-block";
      document.getElementById("holoWebImg").src = holo.web_image;
      document.getElementById("holoWebCaption").textContent = holo.web_caption || "";
    } else {
      webBtn.style.display = "none";
    }

    isExploded = false;
    explodeFactor = 0;
    document.getElementById("explodeBtn").classList.remove("active");

    updateStepUI();
    switchHoloTab("svg");

    // Progression automatique des étapes pendant que J.A.R.V.I.S. explique à l'oral
    if (stepAutoTimer) clearInterval(stepAutoTimer);
    stepAutoTimer = setInterval(() => {
      if (!currentHolo || !currentHolo.steps) return;
      if (currentStepIdx < currentHolo.steps.length - 1) {
        currentStepIdx++;
        updateStepUI();
      } else {
        clearInterval(stepAutoTimer);
        stepAutoTimer = null;
      }
    }, 3200);
  }

  function switchHoloTab(tab) {
    if (!currentHolo) return;
    activeHoloTab = tab;
    if (holoAnimId) cancelAnimationFrame(holoAnimId);

    document.getElementById("tabSvgBtn").classList.toggle("active", tab === "svg");
    document.getElementById("tab3dBtn").classList.toggle("active", tab === "3d");
    document.getElementById("tabWebBtn").classList.toggle("active", tab === "web");
    document.getElementById("explodeBtn").style.display = (tab === "3d") ? "inline-block" : "none";

    const svgCont = document.getElementById("holoSvgContainer");
    const webView = document.getElementById("holoWebView");

    svgCont.style.display = "none";
    holoCanvas.style.display = "none";
    webView.style.display = "none";

    if (tab === "web") {
      webView.style.display = "flex";
    } else if (tab === "svg") {
      svgCont.style.display = "flex";
      renderInteractiveSVG();
    } else {
      holoCanvas.style.display = "block";
      start3DRenderer();
    }
  }

  function renderInteractiveSVG() {
    const svgCont = document.getElementById("holoSvgContainer");
    const elems = currentHolo.svg_elements || [];
    const activePart = (currentHolo.steps && currentHolo.steps[currentStepIdx])
      ? currentHolo.steps[currentStepIdx].active_part
      : currentStepIdx;

    let boxIndex = 0;
    let shapesMarkup = `
      <defs>
        <marker id="arrowGreen" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L0,6 L7,3 z" fill="#00ff88" />
        </marker>
        <filter id="glow"><feGaussianBlur stdDeviation="2.5" result="coloredBlur"/><feMerge><feMergeNode in="coloredBlur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <g stroke="rgba(0,229,255,0.08)" stroke-width="1">
        <line x1="0" y1="42" x2="320" y2="42"/><line x1="0" y1="85" x2="320" y2="85"/><line x1="0" y1="128" x2="320" y2="128"/>
        <line x1="80" y1="0" x2="80" y2="170"/><line x1="160" y1="0" x2="160" y2="170"/><line x1="240" y1="0" x2="240" y2="170"/>
      </g>
    `;

    elems.forEach(el => {
      const kind = (el.kind || "box").toLowerCase();
      if (kind === "arrow") {
        shapesMarkup += `<line x1="${el.x}" y1="${el.y}" x2="${el.x2 || el.x + 35}" y2="${el.y2 || el.y}" stroke="#00ff88" stroke-width="2.2" stroke-dasharray="4 3" marker-end="url(#arrowGreen)"/>`;
        return;
      }
      const isHighlighted = (boxIndex === activePart);
      boxIndex++;
      const stroke = isHighlighted ? "#00ff88" : (el.color || "#00e5ff");
      const fill = isHighlighted ? "rgba(0, 255, 136, 0.24)" : "rgba(0, 229, 255, 0.10)";
      const filterAttr = isHighlighted ? 'filter="url(#glow)"' : "";

      if (kind === "circle") {
        const r = Math.min(el.w || 46, el.h || 46) / 2;
        shapesMarkup += `
          <circle cx="${el.x}" cy="${el.y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${isHighlighted ? 2.5 : 1.5}" ${filterAttr}/>
          <text x="${el.x}" y="${el.y + 4}" fill="#ffffff" font-size="10" font-weight="bold" text-anchor="middle">${(el.label || "").slice(0, 14)}</text>
        `;
      } else {
        const w = el.w || 70, h = el.h || 38;
        shapesMarkup += `
          <rect x="${el.x}" y="${el.y}" width="${w}" height="${h}" rx="7" fill="${fill}" stroke="${stroke}" stroke-width="${isHighlighted ? 2.5 : 1.5}" ${filterAttr}/>
          <text x="${el.x + w / 2}" y="${el.y + h / 2 + 4}" fill="#ffffff" font-size="10" font-weight="bold" text-anchor="middle">${(el.label || "").slice(0, 14)}</text>
        `;
      }
    });

    svgCont.innerHTML = `<svg viewBox="0 0 320 170" width="100%" height="100%">${shapesMarkup}</svg>`;
  }

  function start3DRenderer() {
    const bodyEl = document.querySelector(".holo-body");
    holoCanvas.width = bodyEl.clientWidth || 340;
    holoCanvas.height = bodyEl.clientHeight || 195;
    const ctx = holoCanvas.getContext("2d");
    const parts = currentHolo.parts || [];

    function project3D(x, y, z) {
      const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
      const x1 = x * cosY - z * sinY;
      const z1 = z * cosY + x * sinY;
      const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
      const y2 = y * cosX - z1 * sinX;
      const z2 = z1 * cosX + y * sinX;
      const scale = 250 / (250 + z2);
      return { x: holoCanvas.width / 2 + x1 * scale, y: holoCanvas.height / 2 + y2 * scale, scale };
    }

    function loop3D() {
      ctx.clearRect(0, 0, holoCanvas.width, holoCanvas.height);
      if (!dragging) rotY += 0.015;
      const targetExp = isExploded ? 1.7 : 0;
      explodeFactor += (targetExp - explodeFactor) * 0.1;

      const activePart = (currentHolo.steps && currentHolo.steps[currentStepIdx])
        ? currentHolo.steps[currentStepIdx].active_part
        : -1;

      ctx.strokeStyle = "rgba(0, 229, 255, 0.14)";
      ctx.lineWidth = 1;
      for (let g = -60; g <= 60; g += 30) {
        const p1 = project3D(g, 52, -60), p2 = project3D(g, 52, 60);
        ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
        const p3 = project3D(-60, 52, g), p4 = project3D(60, 52, g);
        ctx.beginPath(); ctx.moveTo(p3.x, p3.y); ctx.lineTo(p4.x, p4.y); ctx.stroke();
      }

      const centers = [];
      parts.forEach((part, idx) => {
        const base = part.pos || [0, 0, 0];
        const isFocus = (idx === activePart);
        const angle = (idx / Math.max(parts.length, 1)) * Math.PI * 2;
        const dx = (base[0] !== 0 || base[1] !== 0 || base[2] !== 0) ? base[0] * 0.65 : Math.cos(angle) * 26;
        const dy = (base[1] !== 0) ? base[1] * 0.65 : (idx % 2 === 0 ? -20 : 20);
        const dz = (base[2] !== 0) ? base[2] * 0.65 : Math.sin(angle) * 26;

        const extraFocus = isFocus ? 0.45 : 0;
        const proj = project3D(
          base[0] + dx * (explodeFactor + extraFocus),
          base[1] + dy * (explodeFactor + extraFocus),
          base[2] + dz * (explodeFactor + extraFocus)
        );
        centers.push({ proj, name: part.name || "", isFocus });

        const r = (part.size || 22) * proj.scale * (isFocus ? 1.18 : 1.0);
        ctx.strokeStyle = isFocus ? "#00ff88" : (part.color || "#00e5ff");
        ctx.lineWidth = isFocus ? 3 : 1.8;

        if (part.shape === "ring") {
          ctx.beginPath(); ctx.ellipse(proj.x, proj.y, r, r * 0.4, rotY, 0, Math.PI * 2); ctx.stroke();
        } else if (part.shape === "cylinder") {
          ctx.strokeRect(proj.x - r * 0.55, proj.y - r * 0.7, r * 1.1, r * 1.4);
          ctx.beginPath(); ctx.ellipse(proj.x, proj.y - r * 0.7, r * 0.55, r * 0.2, 0, 0, Math.PI * 2); ctx.stroke();
        } else if (part.shape === "pyramid") {
          ctx.beginPath();
          ctx.moveTo(proj.x, proj.y - r * 0.85);
          ctx.lineTo(proj.x - r * 0.75, proj.y + r * 0.65);
          ctx.lineTo(proj.x + r * 0.75, proj.y + r * 0.65);
          ctx.closePath(); ctx.stroke();
        } else if (part.shape === "cube") {
          ctx.strokeRect(proj.x - r * 0.65, proj.y - r * 0.65, r * 1.3, r * 1.3);
        } else {
          ctx.beginPath(); ctx.arc(proj.x, proj.y, r * 0.72, 0, Math.PI * 2); ctx.stroke();
          ctx.beginPath(); ctx.ellipse(proj.x, proj.y, r * 0.72, r * 0.26, 0, 0, Math.PI * 2); ctx.stroke();
        }
      });

      ctx.strokeStyle = "rgba(0, 255, 136, 0.35)";
      ctx.setLineDash([4, 4]);
      for (let i = 0; i < centers.length - 1; i++) {
        ctx.beginPath();
        ctx.moveTo(centers[i].proj.x, centers[i].proj.y);
        ctx.lineTo(centers[i + 1].proj.x, centers[i + 1].proj.y);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      centers.forEach((c, idx) => {
        const offsetY = (idx % 2 === 0) ? -14 : 18;
        ctx.fillStyle = c.isFocus ? "#00ff88" : "#ffffff";
        ctx.font = c.isFocus ? "bold 10px monospace" : "9px monospace";
        ctx.textAlign = "center";
        ctx.fillText(c.name.slice(0, 16), c.proj.x, c.proj.y + offsetY);
      });

      holoAnimId = requestAnimationFrame(loop3D);
    }
    loop3D();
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
