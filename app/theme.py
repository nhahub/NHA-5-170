"""Visual theme for the Streamlit app: dark glass UI over an animated 3D night-road scene.

Pure CSS (3D transforms + keyframe animations) - no JavaScript or extra libraries, so it runs
smoothly in Chrome/Edge/Firefox and inside Streamlit's sanitised Markdown. Animations are
disabled automatically for users who ask for reduced motion.
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, p, label, input, textarea, h1, h2, h3, h4, h5, li, .stMarkdown { font-family: 'Inter', system-ui, sans-serif; }
:root { --lane:#F5B700; --ink:#F3F4F6; --muted:#9CA3AF; --line:rgba(255,255,255,.09);
        --card:rgba(13,18,33,.72); --card2:rgba(20,27,48,.78); --blue:#3B82F6; --red:#EF4444; --green:#22C55E; }

/* ---- let the 3D scene show through Streamlit's own layers ---- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }
body { background: #060913 !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: rgba(8,12,24,.78) !important; backdrop-filter: blur(16px);
        border-right: 1px solid var(--line); }
/* No transform / filter / backdrop-filter / z-index on the page container: any of those would make it the
   containing block of the fixed 3D scene and pull the scene in front of the content. */
.block-container { padding: 1.6rem 2rem 3rem; max-width: 1220px; margin-top: 1rem;
        background: linear-gradient(180deg, rgba(6,9,19,.70), rgba(6,9,19,.62));
        border: 1px solid rgba(255,255,255,.05); border-radius: 28px; box-shadow: 0 40px 120px rgba(0,0,0,.35); }
#MainMenu, footer { visibility: hidden; }
div[data-testid="stTabs"] button p { font-size: .98rem; font-weight: 600; }
div[data-testid="stTabs"] [data-baseweb="tab-list"] { background: var(--card); backdrop-filter: blur(12px);
        border: 1px solid var(--line); border-radius: 14px; padding: 4px 8px; gap: 4px; }
div[data-testid="stVerticalBlockBorderWrapper"] > div[style*="border"], div[data-testid="stExpander"] {
        background: var(--card); backdrop-filter: blur(10px); }
[data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.04); border: 1px dashed rgba(255,255,255,.18); }
[data-testid="stImage"] img { border-radius: 12px; }

/* ---- hero ---- */
.hero { background: linear-gradient(135deg, rgba(17,24,39,.86) 0%, rgba(30,41,59,.72) 100%);
        backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,.12); border-radius: 22px;
        padding: 30px 34px 48px; color: #fff; position: relative; overflow: hidden;
        display: flex; gap: 28px; align-items: center; box-shadow: 0 30px 80px rgba(0,0,0,.45);
        animation: rise .8s ease-out both; }
.hero:before { content: ""; position: absolute; top: -60%; left: -30%; width: 40%; height: 220%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,.10), transparent);
        transform: rotate(18deg); animation: shine 7s ease-in-out infinite; }
.hero:after { content: ""; position: absolute; left: 0; right: 0; bottom: 18px; height: 6px;
        background: repeating-linear-gradient(90deg, var(--lane) 0 44px, transparent 44px 80px);
        animation: dash 1.2s linear infinite; }
.hero h1 { font-size: 2.3rem; font-weight: 900; margin: 0; letter-spacing: -.025em; line-height: 1.12;
        background: linear-gradient(90deg, #fff 0%, #dbeafe 60%, #fde68a 100%); -webkit-background-clip: text;
        background-clip: text; color: transparent; }
.hero p { color: #CBD5E1; margin: 8px 0 16px; font-size: 1.02rem; max-width: 720px; }
.hero-sign { flex: 0 0 auto; perspective: 600px; }
.hero-sign > div { width: 104px; height: 104px; transform-style: preserve-3d; animation: sway 5s ease-in-out infinite alternate; }
.chip { display: inline-block; background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.16);
        border-radius: 999px; padding: 5px 13px; margin: 0 8px 8px 0; font-size: .84rem; color: #F3F4F6; }
.chip b { color: var(--lane); font-weight: 800; }

/* ---- cards & widgets ---- */
.card, .kpi, .step { background: var(--card); backdrop-filter: blur(12px); border: 1px solid var(--line);
        border-radius: 18px; box-shadow: 0 18px 50px rgba(0,0,0,.35); animation: rise .6s ease-out both; }
.card { padding: 20px 22px; }
.eyebrow { font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.result-name { font-size: 1.85rem; font-weight: 900; color: var(--ink); line-height: 1.2; margin: 6px 0 10px; }
.pill { display: inline-block; border-radius: 999px; padding: 3px 11px; font-size: .78rem; font-weight: 600;
        margin-right: 6px; border: 1px solid transparent; }
.meter { height: 12px; background: rgba(255,255,255,.08); border-radius: 99px; overflow: hidden; margin: 6px 0 4px; }
.meter > i { display: block; height: 100%; border-radius: 99px; animation: grow 1s cubic-bezier(.2,.8,.2,1) both;
        transform-origin: left; box-shadow: 0 0 18px currentColor; }
.conf-row { display: flex; justify-content: space-between; align-items: baseline; margin-top: 16px; }
.conf-val { font-size: 2.2rem; font-weight: 900; color: var(--ink); }
.bar-row { display: grid; grid-template-columns: 26px 1fr 34% 58px; align-items: center; gap: 10px;
        font-size: .9rem; padding: 8px 0; border-bottom: 1px dashed rgba(255,255,255,.08); color: var(--ink); }
.bar-row:last-child { border-bottom: 0; }
.bar-row .rk { color: var(--muted); font-weight: 600; }
.bar-row .nm { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-row .pc { text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; }
.bar { height: 8px; background: rgba(255,255,255,.08); border-radius: 99px; overflow: hidden; }
.bar > i { display: block; height: 100%; background: var(--blue); border-radius: 99px;
        animation: grow 1.1s cubic-bezier(.2,.8,.2,1) both; transform-origin: left; }
.muted { color: var(--muted); font-size: .86rem; }
.kpi { padding: 16px 18px; height: 100%; }
.kpi .v { font-size: 1.75rem; font-weight: 900; color: var(--ink); margin-top: 4px; }
.kpi .s { color: var(--muted); font-size: .8rem; margin-top: 2px; }
.kpi.accent { border-top: 3px solid var(--lane); }
.step { padding: 16px 18px; height: 100%; }
.step .n { width: 32px; height: 32px; border-radius: 50%; background: var(--lane); color: #111;
        display: flex; align-items: center; justify-content: center; font-weight: 900; margin-bottom: 8px; }
.step h4 { margin: 0 0 4px; font-size: 1rem; color: var(--ink); }
.empty { border: 2px dashed rgba(255,255,255,.14); border-radius: 18px; padding: 46px 20px; text-align: center;
        color: var(--muted); background: rgba(13,18,33,.55); backdrop-filter: blur(8px); }
.side-brand { display: flex; gap: 10px; align-items: center; margin-bottom: 6px; }
.side-brand b { font-size: 1.05rem; }
.status { display: inline-flex; align-items: center; gap: 7px; font-size: .85rem; font-weight: 600; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; animation: pulse 2s ease-in-out infinite; }
.tile-name { font-size: .82rem; font-weight: 600; line-height: 1.25; min-height: 2.1em; margin-top: 4px; }
.warn { background: rgba(245,158,11,.12); border: 1px solid rgba(245,158,11,.35); color: #FCD34D;
        border-radius: 12px; padding: 10px 14px; font-size: .88rem; margin-top: 12px; }

/* ---- animations ---- */
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes shine { 0%, 60% { left: -40%; } 100% { left: 130%; } }
@keyframes dash { to { background-position: -80px 0; } }
@keyframes pulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(34,197,94,.6); } 50% { box-shadow: 0 0 0 6px rgba(34,197,94,0); } }

/* =================================================================== 3D background scene */
#tsr-bg { position: fixed; inset: 0; z-index: -1; overflow: hidden; pointer-events: none; background: #060913; }
#tsr-bg .sky { position: absolute; inset: 0;
        background: radial-gradient(120% 60% at 50% 58%, rgba(59,130,246,.30) 0%, transparent 55%),
                    radial-gradient(60% 40% at 85% 12%, rgba(124,58,237,.28) 0%, transparent 60%),
                    radial-gradient(50% 35% at 12% 18%, rgba(14,165,233,.18) 0%, transparent 60%),
                    linear-gradient(180deg, #050812 0%, #0a1024 50%, #111a3a 58%, #05070f 100%);
        animation: skyshift 20s ease-in-out infinite alternate; }
#tsr-bg .stars { position: absolute; inset: 0 0 45% 0; opacity: .8; animation: twinkle 5s ease-in-out infinite alternate;
        background-image:
          radial-gradient(1.2px 1.2px at 8% 22%, #fff 50%, transparent 52%), radial-gradient(1px 1px at 18% 64%, #fff 50%, transparent 52%),
          radial-gradient(1.4px 1.4px at 27% 12%, #fff 50%, transparent 52%), radial-gradient(1px 1px at 36% 40%, #cbd5e1 50%, transparent 52%),
          radial-gradient(1.2px 1.2px at 47% 18%, #fff 50%, transparent 52%), radial-gradient(1px 1px at 58% 55%, #fff 50%, transparent 52%),
          radial-gradient(1.5px 1.5px at 66% 8%, #fde68a 50%, transparent 52%), radial-gradient(1px 1px at 74% 36%, #fff 50%, transparent 52%),
          radial-gradient(1.2px 1.2px at 83% 60%, #fff 50%, transparent 52%), radial-gradient(1px 1px at 92% 20%, #cbd5e1 50%, transparent 52%),
          radial-gradient(1px 1px at 4% 48%, #fff 50%, transparent 52%), radial-gradient(1.3px 1.3px at 97% 44%, #fff 50%, transparent 52%); }
#tsr-bg .horizon { position: absolute; left: 0; right: 0; top: 57%; height: 2px;
        background: linear-gradient(90deg, transparent, rgba(245,183,0,.7), rgba(96,165,250,.8), rgba(245,183,0,.7), transparent);
        box-shadow: 0 0 60px 18px rgba(59,130,246,.25); }
#tsr-bg .city { position: absolute; left: 0; right: 0; top: calc(57% - 46px); height: 46px; opacity: .55;
        background:
          linear-gradient(#0b1020,#0b1020) 3% 100%/4% 60% no-repeat, linear-gradient(#0b1020,#0b1020) 8% 100%/3% 85% no-repeat,
          linear-gradient(#0b1020,#0b1020) 12% 100%/5% 45% no-repeat, linear-gradient(#0b1020,#0b1020) 19% 100%/2.5% 95% no-repeat,
          linear-gradient(#0b1020,#0b1020) 24% 100%/4% 55% no-repeat, linear-gradient(#0b1020,#0b1020) 70% 100%/3% 70% no-repeat,
          linear-gradient(#0b1020,#0b1020) 75% 100%/5% 50% no-repeat, linear-gradient(#0b1020,#0b1020) 82% 100%/2.5% 100% no-repeat,
          linear-gradient(#0b1020,#0b1020) 87% 100%/4% 62% no-repeat, linear-gradient(#0b1020,#0b1020) 93% 100%/3% 80% no-repeat; }
#tsr-bg .floor { position: absolute; left: -50%; right: -50%; top: 57%; bottom: 0; perspective: 300px; perspective-origin: 50% 0%; }
#tsr-bg .grid { position: absolute; inset: 0; transform-origin: 50% 0%; transform: rotateX(62deg) scaleY(2.2);
        background-image: linear-gradient(rgba(96,165,250,.20) 1px, transparent 1px),
                          linear-gradient(90deg, rgba(96,165,250,.16) 1px, transparent 1px);
        background-size: 70px 70px; animation: gridmove 1.4s linear infinite;
        -webkit-mask-image: linear-gradient(180deg, transparent 0%, #000 25%); mask-image: linear-gradient(180deg, transparent 0%, #000 25%); }
#tsr-bg .road { position: absolute; left: 50%; top: 0; bottom: 0; width: 30%; transform-origin: 50% 0%;
        transform: translateX(-50%) rotateX(62deg) scaleY(2.2);
        background: linear-gradient(90deg, rgba(255,255,255,.75) 0 2px, #0d1117 2px calc(100% - 2px), rgba(255,255,255,.75) calc(100% - 2px));
        -webkit-mask-image: linear-gradient(180deg, transparent 0%, #000 18%); mask-image: linear-gradient(180deg, transparent 0%, #000 18%);
        box-shadow: 0 0 120px rgba(0,0,0,.8); }
#tsr-bg .lane { position: absolute; left: 50%; top: 0; bottom: 0; width: 1.4%; transform: translateX(-50%);
        background: repeating-linear-gradient(180deg, var(--lane) 0 36px, transparent 36px 84px);
        animation: lanemove .55s linear infinite; filter: drop-shadow(0 0 6px rgba(245,183,0,.8)); }
#tsr-bg .car { position: absolute; width: 7%; height: 5%; border-radius: 40%; animation: drive linear infinite; }
#tsr-bg .car.a { left: 22%; background: #fff; box-shadow: 0 0 22px 8px rgba(255,255,255,.65); animation-duration: 3.4s; }
#tsr-bg .car.b { left: 70%; background: #ef4444; box-shadow: 0 0 22px 8px rgba(239,68,68,.65); animation-duration: 5s; animation-delay: -2s; animation-direction: reverse; }
#tsr-bg .car.c { left: 28%; background: #fde68a; box-shadow: 0 0 22px 8px rgba(253,230,138,.6); animation-duration: 4.2s; animation-delay: -3s; }

/* floating 3D traffic signs */
#tsr-bg .holder { position: absolute; perspective: 700px; animation: float 7s ease-in-out infinite alternate; }
#tsr-bg .h1 { left: 3.5%; top: 16%; } #tsr-bg .h2 { right: 4%; top: 13%; animation-delay: -2s; }
#tsr-bg .h3 { left: 6%; top: 66%; animation-delay: -4s; } #tsr-bg .h4 { right: 6.5%; top: 64%; animation-delay: -1s; }
.s3d { position: relative; width: 118px; height: 118px; transform-style: preserve-3d; animation: sway 6s ease-in-out infinite alternate; }
.s3d.spin { animation: spin 16s linear infinite; }
.s3d .pole { position: absolute; left: 50%; top: 100%; width: 9px; height: 150px; margin-left: -4.5px; transform: translateZ(-3px);
        background: linear-gradient(90deg, #374151, #9ca3af 45%, #4b5563); border-radius: 3px; }
.s3d .face, .s3d .back, .s3d .mid { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }
.s3d .face { transform: translateZ(4px); backface-visibility: hidden; font-weight: 900; color: #111;
        filter: drop-shadow(0 16px 26px rgba(0,0,0,.6)); }
.s3d .mid { transform: translateZ(0); background: #6b7280; }
.s3d .back { transform: rotateY(180deg) translateZ(4px); backface-visibility: hidden;
        background: linear-gradient(135deg, #d1d5db, #6b7280 60%, #4b5563); }
.round, .round .mid, .round .back { border-radius: 50%; }
.s3d .limit { border-radius: 50%; background: #fff; box-shadow: inset 0 0 0 13px #d62828, inset 0 0 0 16px #fff;
        font-size: 42px; letter-spacing: -1px; }
.s3d .ahead { border-radius: 50%; background: radial-gradient(circle at 35% 30%, #3b82f6, #1d4ed8 60%, #1e3a8a);
        box-shadow: inset 0 0 0 4px #fff; color: #fff; font-size: 54px; }
.octa, .octa .mid, .octa .back, .octa .face { clip-path: polygon(29% 0, 71% 0, 100% 29%, 100% 71%, 71% 100%, 29% 100%, 0 71%, 0 29%); }
.s3d .stop { background: radial-gradient(circle at 35% 30%, #ef4444, #b91c1c 70%); color: #fff; font-size: 31px; letter-spacing: 1px; }
.s3d .stop span { border: 3px solid #fff; padding: 2px 4px; border-radius: 6px; }
.tri, .tri .mid, .tri .back, .tri .face { clip-path: polygon(50% 3%, 99% 93%, 1% 93%); }
.s3d .warn3d { background: #d62828; }
.s3d .warn3d i { position: absolute; inset: 0; clip-path: polygon(50% 24%, 82% 83%, 18% 83%); background: #fff; }
.s3d .warn3d b { position: relative; margin-top: 30px; font-size: 40px; }
/* AI detection box tracking a sign */
.hud { position: absolute; inset: -20px -20px -24px -20px; border-radius: 6px; animation: hudpulse 2.4s ease-in-out infinite; }
.hud i { position: absolute; width: 22px; height: 22px; border-color: #22c55e; border-style: solid; }
.hud i:nth-child(1) { left: 0; top: 0; border-width: 3px 0 0 3px; } .hud i:nth-child(2) { right: 0; top: 0; border-width: 3px 3px 0 0; }
.hud i:nth-child(3) { left: 0; bottom: 0; border-width: 0 0 3px 3px; } .hud i:nth-child(4) { right: 0; bottom: 0; border-width: 0 3px 3px 0; }
.hud b { position: absolute; left: -3px; top: -30px; white-space: nowrap; background: #22c55e; color: #052e16;
        font: 800 12px/1 Inter, sans-serif; padding: 6px 9px; border-radius: 6px; }
.hud .scan { position: absolute; left: 4px; right: 4px; height: 2px; background: linear-gradient(90deg, transparent, #4ade80, transparent);
        box-shadow: 0 0 12px #4ade80; animation: scan 2.2s ease-in-out infinite; }

@keyframes skyshift { to { filter: hue-rotate(22deg) brightness(1.08); } }
@keyframes twinkle { from { opacity: .45; } to { opacity: .95; } }
@keyframes gridmove { to { background-position: 0 70px; } }
@keyframes lanemove { to { background-position: 0 84px; } }
@keyframes drive { from { top: -8%; transform: scale(.4); opacity: 0; } 15% { opacity: 1; } to { top: 104%; transform: scale(1.3); opacity: 1; } }
@keyframes float { from { transform: translateY(-16px); } to { transform: translateY(18px); } }
@keyframes sway { from { transform: rotateY(-38deg) rotateX(10deg); } to { transform: rotateY(38deg) rotateX(-8deg); } }
@keyframes spin { to { transform: rotateY(360deg); } }
@keyframes hudpulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); } 50% { box-shadow: 0 0 30px 2px rgba(34,197,94,.35); } }
@keyframes scan { 0% { top: 6%; } 50% { top: 90%; } 100% { top: 6%; } }

@media (max-width: 1100px) { #tsr-bg .h3, #tsr-bg .h4 { display: none; } }
@media (max-width: 760px) { .block-container { padding: 1rem .9rem 2rem; border-radius: 18px; } }
@media (max-width: 640px) { .hero { padding: 22px 20px 40px; } .hero h1 { font-size: 1.6rem; } .hero-sign { display: none; }
        #tsr-bg .holder { display: none; } }
@media (prefers-reduced-motion: reduce) { *, *:before, *:after { animation: none !important; } }
</style>
"""

BACKGROUND = """
<div id="tsr-bg" aria-hidden="true">
  <div class="sky"></div><div class="stars"></div><div class="city"></div><div class="horizon"></div>
  <div class="floor"><div class="grid"></div>
    <div class="road"><div class="lane"></div><div class="car a"></div><div class="car b"></div><div class="car c"></div></div>
  </div>
  <div class="holder h1"><div class="s3d octa"><div class="pole"></div><div class="back"></div><div class="mid"></div>
    <div class="face stop"><span>STOP</span></div></div></div>
  <div class="holder h2"><div class="s3d round"><div class="pole"></div><div class="back"></div><div class="mid"></div>
    <div class="face limit">50</div></div>
    <div class="hud"><i></i><i></i><i></i><i></i><div class="scan"></div><b>Speed limit (50km/h) · 99.1%</b></div></div>
  <div class="holder h3"><div class="s3d tri spin"><div class="pole"></div><div class="back"></div><div class="mid"></div>
    <div class="face warn3d"><i></i><b>!</b></div></div></div>
  <div class="holder h4"><div class="s3d round"><div class="pole"></div><div class="back"></div><div class="mid"></div>
    <div class="face ahead">&#8679;</div></div></div>
</div>
"""

HERO_SIGN = """<div class="hero-sign"><div class="s3d round" style="width:104px;height:104px">
<div class="back"></div><div class="mid"></div><div class="face limit" style="font-size:34px">AI</div></div></div>"""
