"""Visite l'application avec un navigateur ; si elle dort, clique sur « Yes, get this app back up! »."""
import os
import re

from playwright.sync_api import TimeoutError as Delai
from playwright.sync_api import sync_playwright

URL = os.environ.get("URL_APP", "https://cacoascan.streamlit.app/")

with sync_playwright() as p:
    navigateur = p.chromium.launch()
    page = navigateur.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_timeout(8_000)
    bouton = page.get_by_role("button", name=re.compile("get this app back up", re.I))
    if bouton.count():
        print("Application en veille : réveil demandé.")
        bouton.first.click()
        page.wait_for_timeout(120_000)  # le temps que l'application redémarre
    else:
        print("Application déjà éveillée.")
    # vérifie que l'application répond (elle est affichée dans un cadre)
    try:
        cadre = next((f for f in page.frames if f != page.main_frame), page.main_frame)
        cadre.get_by_text("CacaoScan").first.wait_for(timeout=60_000)
        print("CacaoScan répond.")
    except Delai:
        print("CacaoScan n'a pas encore répondu ; la prochaine visite réessaiera.")
    navigateur.close()
