"""Écran d'entrée animé, affiché une seule fois par visite, avant l'application.

Fond : la photo de fèves en mouvement lent (zoom et glissement, façon générique de documentaire), poussières de
lumière qui montent, fèves dessinées aux couleurs des trois catégories qui flottent au premier plan. Tout est en
CSS (aucun script, aucune vidéo à télécharger) ; les animations s'arrêtent si le téléphone demande moins de
mouvement (réglage d'accessibilité).
"""
import random

import streamlit as st

import inference as inf
import ui
from ui import html


def feve_svg(couleur: str, taille: int) -> str:
    """Fève stylisée : ovale légèrement asymétrique, sillon central et reflet."""
    clair = "rgba(255,255,255,.28)"
    return (f'<svg width="{taille}" height="{int(taille * .62)}" viewBox="0 0 100 62" xmlns="http://www.w3.org/2000/svg">'
            f'<path d="M6 33 C6 12 30 3 52 4 C78 5 96 16 95 31 C94 48 72 59 48 58 C24 57 6 50 6 33 Z" fill="{couleur}"/>'
            f'<path d="M14 32 C34 25 64 25 87 31" fill="none" stroke="rgba(0,0,0,.28)" stroke-width="3" stroke-linecap="round"/>'
            f'<ellipse cx="38" cy="18" rx="16" ry="5" fill="{clair}" transform="rotate(-8 38 18)"/></svg>')


def afficher(perf: dict | None):
    rnd = random.Random(7)  # même composition à chaque visite
    feves = ""
    for k in range(14):
        c = inf.COULEURS[k % 3]
        t = rnd.randint(34, 78)
        # fèves dans les bandes du haut et du bas et sur les bords, jamais sur le texte
        zone = k % 4
        x, y = ((rnd.uniform(2, 90), rnd.uniform(2, 13)) if zone == 0 else (rnd.uniform(2, 90), rnd.uniform(76, 92)) if zone == 1
                else (rnd.uniform(0, 7), rnd.uniform(15, 72)) if zone == 2 else (rnd.uniform(88, 95), rnd.uniform(15, 72)))
        feves += (f'<span class="ifeve" style="left:{x:.0f}%;top:{y:.0f}%;'
                  f'animation-duration:{rnd.uniform(9, 16):.1f}s;animation-delay:-{rnd.uniform(0, 12):.1f}s;'
                  f'--r0:{rnd.randint(-40, 40)}deg;--r1:{rnd.randint(-40, 40)}deg;--dx:{rnd.randint(-40, 40)}px;'
                  f'--dy:{rnd.randint(-30, -10)}px;opacity:{rnd.uniform(.55, .95):.2f}">{feve_svg(c, t)}</span>')
    grains = "".join(
        f'<i style="left:{rnd.uniform(0, 100):.0f}%;animation-duration:{rnd.uniform(7, 14):.1f}s;'
        f'animation-delay:-{rnd.uniform(0, 14):.1f}s;width:{rnd.uniform(2, 5):.1f}px;height:{rnd.uniform(2, 5):.1f}px"></i>'
        for _ in range(28))
    g = perf["global"] if perf else {"macro_f1": 0.952, "accuracy": 0.942}
    puces = [(ui.fr(g["macro_f1"]), "macro-F1 sur le test"), ("880", "images de test jamais vues"), ("3", "catégories")]
    html(f"""<style>
[data-testid="stSidebar"], [data-testid="stHeader"], [data-testid="stExpandSidebarButton"] {{display: none !important;}}
.block-container {{padding: 0 !important;}}
.intro {{position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; height: 100dvh; z-index: 999990; overflow: hidden; background: #1E1008;}}
.intro .fond {{position: absolute; inset: -6%; background: url(data:image/jpeg;base64,{ui.fichier_b64('banniere.jpg')}) center/cover;
  animation: kenburns 22s ease-in-out infinite alternate; filter: saturate(1.08);}}
@keyframes kenburns {{0% {{transform: scale(1.02) translate(0, 0);}} 100% {{transform: scale(1.18) translate(-3%, -2%);}}}}
.intro .voile {{position: absolute; inset: 0; background:
  radial-gradient(70% 60% at 50% 45%, rgba(30,16,8,.35) 0%, rgba(30,16,8,.78) 70%, rgba(20,10,4,.92) 100%);}}
.intro .grains i {{position: absolute; bottom: -10px; border-radius: 50%; background: rgba(255,214,150,.85);
  box-shadow: 0 0 8px 2px rgba(255,190,110,.55); animation: monte linear infinite;}}
@keyframes monte {{0% {{transform: translateY(0); opacity: 0;}} 10% {{opacity: .9;}} 100% {{transform: translateY(-105vh); opacity: 0;}}}}
.ifeve {{position: absolute; filter: drop-shadow(0 10px 14px rgba(0,0,0,.45)); animation: flotte ease-in-out infinite alternate;}}
@keyframes flotte {{0% {{transform: translate(0, 0) rotate(var(--r0));}} 100% {{transform: translate(var(--dx), var(--dy)) rotate(var(--r1));}}}}
.intro .centre {{position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
  text-align: center; padding: 0 1.4rem 14vh 1.4rem; color: #FBF3E8;}}
.intro .marque {{font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 1.15rem; letter-spacing: .02em;
  color: #E8B66A; opacity: 0; animation: monteFondu .9s .2s forwards;}}
.intro h1 {{font-family: 'Fraunces', Georgia, serif !important; color: #FFF8F0 !important; font-size: clamp(2.1rem, 6vw, 4.2rem);
  line-height: 1.05; margin: .6rem 0 1rem 0 !important; padding: 0 !important; max-width: 900px; text-shadow: 0 4px 30px rgba(0,0,0,.5);
  opacity: 0; animation: monteFondu 1s .5s forwards;}}
.intro p.acc {{font-size: clamp(1rem, 2.2vw, 1.2rem); color: #EADCCD; max-width: 620px; line-height: 1.6; margin: 0;
  opacity: 0; animation: monteFondu 1s .85s forwards;}}
.intro .puces {{display: flex; gap: .6rem; flex-wrap: wrap; justify-content: center; margin-top: 1.6rem; opacity: 0;
  animation: monteFondu 1s 1.15s forwards;}}
.intro .puces div {{background: rgba(255,248,240,.10); border: 1px solid rgba(255,248,240,.24); backdrop-filter: blur(6px);
  border-radius: 14px; padding: .55rem .95rem; font-size: .8rem; color: #D9C6B3;}}
.intro .puces b {{display: block; font-family: 'Fraunces', serif; font-size: 1.25rem; color: #FFF8F0;}}
@keyframes monteFondu {{from {{opacity: 0; transform: translateY(18px);}} to {{opacity: 1; transform: none;}}}}
.st-key-entrer {{position: fixed !important; left: 50%; bottom: 11vh; transform: translateX(-50%); z-index: 999995;
  width: min(320px, 82vw); opacity: 0; animation: apparaitBouton .8s 1.5s forwards;}}
@keyframes apparaitBouton {{to {{opacity: 1;}}}}
.st-key-entrer button {{height: 3.4rem; border-radius: 999px !important; border: none !important; font-size: 1.05rem !important;
  font-weight: 700 !important; color: #2B1A10 !important; background: linear-gradient(135deg, #F2C374, #D9973A) !important;
  box-shadow: 0 14px 34px -10px rgba(217,151,58,.75); transition: transform .15s;}}
.st-key-entrer button:hover {{transform: translateY(-2px);}}
.st-key-entrer button p {{font-size: 1.05rem !important; font-weight: 700 !important; color: #2B1A10 !important;}}
@media (prefers-reduced-motion: reduce) {{ .intro *, .st-key-entrer {{animation: none !important; opacity: 1 !important;}} }}
</style>
<div class="intro"><div class="fond"></div><div class="voile"></div><div class="grains">{grains}</div>{feves}
  <div class="centre"><div class="marque">🫘 CacaoScan</div>
    <h1>Chaque fève a sa couleur.<br>L'IA la lit pour vous.</h1>
    <p class="acc">Une photo suffit : CacaoScan classe la fève de cacao dans l'une des trois catégories du jeu de données,
      indique la confiance du modèle et montre ce qui guide sa décision.</p>
    <div class="puces">{"".join(f"<div><b>{v}</b>{l}</div>" for v, l in puces)}</div>
  </div></div>""")
    with st.container(key="entrer"):
        if st.button("Entrer dans l'application", icon=":material/arrow_forward:", width="stretch"):
            st.session_state.entre = True
            st.rerun()
