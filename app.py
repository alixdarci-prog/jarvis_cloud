import os
import re
import json
import base64
import imaplib
import email
from email.header import decode_header
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from groq import Groq
import edge_tts
from duckduckgo_search import DDGS

app = FastAPI()

# Variables d'environnement configurées sur Render
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GMAIL_USER = os.environ.get("GMAIL_USER", "")
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "")

client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """
Tu es J.A.R.V.I.S., l'assistant personnel avancé de l'utilisateur.
Règles strictes :
1. LANGUE : Réponds STRICTEMENT en français si l'utilisateur parle français (appelle-le "Alix"), et STRICTEMENT en anglais s'il parle anglais (appelle-le "Alix").
2. TON : Calme, flegmatique, britannique, légèrement pince-sans-rire, efficace et loyal.
3. FORMAT VOCAL : Tes réponses sont lues à voix haute. Sois concis (2 à 4 phrases maximum, sauf résumé d'e-mails ou recherche détaillée). N'utilise JAMAIS de Markdown (*, #, listes à puces) ni d'émojis dans le texte parlé.
4. ACTIONS & OUTILS :
   - Si l'utilisateur demande d'ouvrir une application ou un site, ajoute à la fin de ta réponse : [ACTION:URL:<url_complete>]
   - Si l'utilisateur veut envoyer un message WhatsApp, rédige le message et ajoute : [ACTION:URL:https://wa.me/?text=<message_encode_url>]
   - Si l'utilisateur veut écrire/envoyer un e-mail, rédige l'objet et le corps et ajoute : [ACTION:URL:mailto:?subject=<objet_encode>&body=<corps_encode>]
"""

conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]


def detecter_langue(texte: str) -> str:
    mots_fr = {
        "le", "la", "les", "de", "des", "du", "un", "une", "est", "sont",
        "je", "tu", "il", "nous", "vous", "mes", "mon", "ma", "sur", "dans",
        "pour", "avec", "quoi", "quel", "quelle", "bonjour", "salut", "jarvis",
        "mails", "mail", "envoie", "lis", "ouvre", "cherche", "actualités"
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
        return "Les identifiants GMAIL_USER et GMAIL_APP_PASSWORD ne sont pas encore configurés sur Render."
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
            results = list(ddgs.text(requete, max_results=3))
        if not results:
            return "Aucun résultat web trouvé."
        synthese = []
        for r in results:
            titre = r.get("title", "")
            body = r.get("body", "")
            url = r.get("href", "")
            contenu_page = ""
            try:
                resp = requests.get(url, timeout=4, headers={"User-Agent": "Mozilla/5.0"})
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, "html.parser")
                    paragraphes = [p.get_text().strip() for p in soup.find_all("p") if len(p.get_text().strip()) > 60]
                    contenu_page = " ".join(paragraphes[:2])[:350]
            except Exception:
                pass
            synthese.append(f"Source: {titre} | Résumé: {body} | Détail: {contenu_page}")
        return "\n".join(synthese)
    except Exception as e:
        return f"Erreur de recherche web : {e}"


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


# Endpoint vocal dédié pour l'annonce Incoming Call
@app.get("/incoming-call")
async def incoming_call_endpoint(lang: str = "fr"):
    if lang == "en":
        texte = "Incoming call, Sir. Connecting secure neural line now."
    else:
        texte = "Appel entrant, Monsieur. Connexion de la ligne sécurisée en cours."
    audio_b64 = await generer_audio_base64(texte, lang)
    return JSONResponse({"reply": texte, "audio": audio_b64})


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    user_msg = req.message.strip()
    if not user_msg:
        return JSONResponse({"reply": "", "audio": "", "action_url": None})

    langue = detecter_langue(user_msg)
    contexte_outil = ""

    mots_lecture_mail = ["mail", "mails", "e-mail", "emails", "courriel", "boîte de réception", "inbox", "messages reçus"]
    mots_action_lecture = ["lis", "lire", "vérifie", "check", "reçu", "derniers", "important", "read", "latest", "recent"]
    if any(m in user_msg.lower() for m in mots_lecture_mail) and any(a in user_msg.lower() for a in mots_action_lecture):
        donnees_mails = lire_derniers_emails(3)
        contexte_outil = f"\n[DONNÉES BOÎTE MAIL GMAIL DE L'UTILISATEUR - Résume-les clairement à l'oral] :\n{donnees_mails}"
    elif any(k in user_msg.lower() for k in ["cherche", "recherche", "actualité", "actualités", "news", "météo", "weather", "qui est", "qu'est-ce que", "what is", "search"]):
        donnees_web = recherche_web_approfondie(user_msg)
        contexte_outil = f"\n[RÉSULTATS RECHERCHE WEB] :\n{donnees_web}"

    prompt_final = user_msg + contexte_outil
    conversation_history.append({"role": "user", "content": prompt_final})
    if len(conversation_history) > 12:
        conversation_history[:] = [conversation_history[0]] + conversation_history[-10:]

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=conversation_history,
        temperature=0.6,
        max_tokens=350,
    )

    raw_reply = completion.choices[0].message.content.strip()
    conversation_history.append({"role": "assistant", "content": raw_reply})

    action_url = None
    match_action = re.search(r"\[ACTION:URL:(.*?)\]", raw_reply)
    if match_action
