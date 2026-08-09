"""Page Article : intégration du mini-article scientifique du projet."""

import base64
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_ARTICLE = RACINE / "Mini_Article_Groupe_6_3.pdf"

st.set_page_config(page_title="Article", page_icon="📄", layout="wide")
st.title("📄 Mini-article du projet")

if not CHEMIN_ARTICLE.exists():
    st.error(
        f"Article introuvable : `{CHEMIN_ARTICLE.name}` doit se trouver à la "
        "racine du projet."
    )
    st.stop()

octets = CHEMIN_ARTICLE.read_bytes()

st.caption(
    f"{CHEMIN_ARTICLE.name} · {len(octets) / (1024 * 1024):.2f} Mo"
)

st.download_button(
    "⬇️ Télécharger le PDF",
    octets,
    file_name=CHEMIN_ARTICLE.name,
    mime="application/pdf",
    type="primary",
)

st.divider()

# Le PDF est encodé en base64 et servi dans une iframe : cela évite de dépendre
# d'un serveur de fichiers statiques, l'app reste autonome.
encode = base64.b64encode(octets).decode("utf-8")
st.markdown(
    f"""
    <iframe
        src="data:application/pdf;base64,{encode}"
        width="100%"
        height="900"
        style="border:1px solid rgba(128,128,128,0.35); border-radius:8px;"
        title="Mini-article du projet">
    </iframe>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Si l'aperçu reste vide, ton navigateur bloque l'affichage des PDF "
    "intégrés : utilise le bouton de téléchargement ci-dessus."
)
