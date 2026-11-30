import streamlit as st
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO

st.set_page_config(page_title="CROWN VOLLEY AI", page_icon="👑", layout="wide")

st.title("👑 CROWN VOLLEY AI")
st.subheader("Auto Slow-Mo • Winkel-Tracking • HD-Boost • Pro-Coach")

st.info("⚡ 1. High-Speed Scan  |  2. Auto Slow-Mo beim Peak  |  3. Winkel-Overlay  |  4. Fehler- & Pro-Analyse")

st.markdown("### 🔥 Pro-Vorbilder & Slow-Mo Benchmarks")
v1, v2, v3 = st.columns(3)
with v1:
    st.caption("🛡️ Jenia Grebennikov (Libero-Benchmark)")
    st.video("https://youtube.com")
with v2:
    st.caption("🔥 Yuji Nishida (Slow-Mo Spike)")
    st.video("https://youtube.com")
with v3:
    st.caption("🎯 Simeon Nikolov (19y Setter)")
    st.video("https://youtube.com")

st.divider()

@st.cache_resource
def lade_modell():
    return YOLO("yolov8n-pose.pt")

model = lade_modell()

def winkel(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def hd_boost(bild):
    lab = cv2.cvtColor(bild, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
    kb = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
    return cv2.filter2D(kb, -1, kernel)

def overlay_winkel(bild, kp):
    if len(kp) < 16:
        return bild, 180, 180
    kw = winkel(kp, kp, kp) if kp > 0 else 180
    aw = winkel(kp, kp, kp) if kp > 0 else 180
    if kp > 0 and kp > 0:
        cv2.line(bild, (int(kp), int(kp)), (int(kp), int(kp)), (0, 255, 255), 4)
        cv2.line(bild, (int(kp), int(kp)), (int(kp), int(kp)), (0, 255, 255), 4)
        cv2.putText(bild, f"Knie: {int(kw)} Grad", (int(kp)+10, int(kp)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if kp > 0 and kp > 0:
        cv2.line(bild, (int(kp), int(kp)), (int(kp), int(kp)), (255, 0, 255), 4)
        cv2.line(bild, (int(kp), int(kp)), (int(kp), int(kp)), (255, 0, 255), 4)
        cv2.putText(bild, f"Arm: {int(aw)} Grad", (int(kp)+10, int(kp)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    return bild, kw, aw

st.markdown("### 🎬 Deine Video-Analyse & Highlight-Cutter")
c_pos, c_nr = st.columns(2)
pos = c_pos.selectbox("Deine Position:", ["Libero (Grebennikov)", "Diagonal / Außen (Nishida)", "Zuspiel (Nikolov)", "Mittelblock (Simón)"])
trikot_nr = c_nr.text_input("Deine Trikotnummer (z.B. 12):", value="12")

c_opt1, c_opt2 = st.columns(2)
quali_on = c_opt1.checkbox("✨ HD-Qualität hochdrehen (Schärfe & Kontrast)", value=True)
slowmo_on = c_opt2.checkbox("🐢 Auto Slow-Mo + Winkel einzeichnen", value=True)

upload = st.file_uploader("📲 Lade dein Spiel- oder Trainingsvideo hoch:", type=["mp4", "mov", "avi", "mkv"])

if upload is not None:
    if "pfad" not in st.session_state or st.session_state.get("vname") != upload.name:
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tf.write(upload.read())
        st.session_state.pfad, st.session_state.vname = tf.name, upload.name
    vpfad = st.session_state.pfad

    cap = cv2.VideoCapture(vpfad)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dmin = max(1, int((total / fps) / 60))

    c1, c2 = st.columns(2)
    smin = c1.number_input("Start ab Minute:", 0, dmin, 0)
    emin = c2.number_input("Ende bei Minute:", 1, dmin + 1, min(3, dmin + 1))

    sframe = int(smin * 60 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, sframe)
    ret, bild0 = cap.read()
    cap.release()

    if ret:
        vorschau = hd_boost(bild0.copy()) if quali_on else bild0.copy()
        res0 = model(vorschau, verbose=False)
        spieler = {}
        for r in res0:
            if r.boxes is not None:
                for idx, b in enumerate(r.boxes.xyxy.cpu().numpy()):
                    x1, y1, x2, y2 = map(int, b)
                    spieler[idx + 1] = (x1, y1, x2, y2)
                    cv2.rectangle(vorschau, (x1, y1), (x2, y2), (255, 200, 0), 3)
                    cv2.putText(vorschau, f"Spieler {idx+1}", (x1, max(30, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 0), 3)

        st.image(cv2.cvtColor(vorschau, cv2.COLOR_BGR2RGB), use_container_width=True)

        if spieler:
            nr = st.selectbox(f"Bestätige dich im Bild (Trikot #{trikot_nr}), damit du nicht mit dem 2. Libero verwechselt wirst:", list(spieler.keys()))
            if st.button("👑 HIGHLIGHTS SCHNEIDEN, QUALITÄT BOOSTEN & FEHLER ANALYSIEREN"):
                sb = spieler[nr]
                sz = ((sb+sb)/2, (sb+sb)/2)
                cap = cv2.VideoCapture(vpfad)
                cap.set(cv2.CAP_PROP_POS_FRAMES, sframe)
                eframe = int(emin * 60 * fps)
                info, prog = st.empty(), st.progress(0)
                zid, peaks, fehler_liste, lh, af = None, [], [], None, sframe
                info.info(f"⚡ KI verfolgt Spieler #{trikot_nr} und sucht Highlights & Technik-Fehler...")

                while cap.isOpened() and af < eframe:
                    ret, fr = cap.read()
                    if not ret:
                        break
                    af += 1
                    if af % 5 != 0:
                        continue
                    prog.progress(min(1.0, (af - sframe) / max(1, (eframe - sframe))))
                    for r in model.track(fr, persist=True, verbose=False):
                        if r.boxes is None or r.boxes.id is None or r.keypoints is None:
                            continue
                        boxes, ids, kps = r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().numpy(), r.keypoints.xy.cpu().numpy()
                        if zid is None:
                            best = 999999
                            for b, tid in zip(boxes, ids):
                                d = np.hypot((b+b)/2 - sz, (b+b)/2 - sz)
                                if d < best:
                                    best, zid = d, tid
                        for b, tid, kp in zip(boxes, ids, kps):
                            if tid != zid or len(kp) < 16:
                                continue
                            kw = winkel(kp, kp, kp) if kp > 0 else 180
                            aw = winkel(kp, kp, kp) if kp > 0 else 180
                            tp = np.hypot(kp-lh, kp-lh) if (kp > 0 and lh) else 0
                            if kp > 0:
                                lh = (kp, kp)

                            ist_peak = ("Libero" in pos and (kw < 118 or tp > 22)) or ("Diagonal" in pos and aw > 148 and tp > 20) or ("Zuspiel" in pos and kp < kp and kw < 145) or ("Mittelblock" in pos and kp < kp and tp > 18)
                            if ist_peak and (not peaks or (af - peaks[-1]) > int(fps * 6)):
                                peaks.append((af, kw, aw))

                            # Fehler-Erkennung sammeln
                            if "Libero" in pos and 145 < kw < 172 and tp > 8:
                                fehler_liste.append((af, f"Zu aufrechte Abwehrhaltung ({int(kw)}°) – du stehst auf zu hohen Beinen."))
                            elif "Diagonal" in pos and tp > 18 and aw < 135:
                                fehler_liste.append((af, f"Schlagarm zu stark gebeugt ({int(aw)}°) – du verschenkst Schlaghöhe."))
                cap.release()

                st.subheader("📋 Dein Technik- & Fehler-Report")
                if fehler_liste:
                    st.warning(f"⚠️ Häufigster erkannter Fehler bei #{trikot_nr}: {fehler_liste} | 💡 Verbesserung: {'Geh vor dem Ballkontakt tiefer in die Knie (95°-110° wie Grebennikov)!' if 'Libero' in pos else 'Streck den Schlagarm am höchsten Punkt voll durch (170° wie Nishida)!'}")
                else:
                    st.success(f"✅ Starke Grundhaltung von #{trikot_nr} im gesamten Abschnitt!")

                if not peaks:
                    info.warning("Keine extremen Peak-Szenen in diesem Abschnitt – wähle einen anderen Minuten-Bereich!")
                else:
                    info.info(f"✂️ Schneide {len(peaks)} HD Slow-Mo Highlight-Clips...")
                    cap = cv2.VideoCapture(vpfad)
                    br, ho = int(cap.get(3)), int(cap.get(4))
                    for i, (pf, kw, aw) in enumerate(peaks):
                        cs, ce = max(0, pf - int(fps*2.5)), min(total-1, pf + int(fps*2.0))
                        ss, se = pf - int(fps*0.6), pf + int(fps*0.6)
                        outp = f"crown_nr{trikot_nr}_clip{i+1}.mp4"
                        out = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (br, ho))
                        cap.set(cv2.CAP_PROP_POS_FRAMES, cs)
                        for fi in range(cs, ce):
                            ret, fb = cap.read()
                            if not ret:
                                break
                            if quali_on:
                                fb = hd_boost(fb)
                            if slowmo_on and ss <= fi <= se:
                                for rs in model(fb, verbose=False):
                                    if rs.keypoints is not None and len(rs.keypoints.xy) > 0:
                                        fb, _, _ = overlay_winkel(fb, rs.keypoints.xy.cpu().numpy())
                                cv2.putText(fb, f"CROWN SLOW-MO #{trikot_nr}", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 215, 255), 3)
                                for _ in range(3):
                                    out.write(fb)
                            else:
                                out.write(fb)
                        out.release()

                        zeit_sek = int(pf / fps)
                        min_txt = f"{zeit_sek // 60}:{zeit_sek % 60:02d} Min."bewertung = f"Kniewinkel: {int(kw)}° (Grebennikov-Ziel: 95°–110°)" if "Libero" in pos else f"Armwinkel: {int(aw)}° (Nishida-Ziel: 165°–175°)"
st.success(f"👑 Highlight #{i+1} bei {min_txt} | {bewertung}")
with open(outp, "rb") as vf:
st.download_button(f"⬇️ Highlight #{i+1} herunterladen", vf.read(), f"Crown_Nr{trikot_nr}_Clip{i+1}.mp4", "video/mp4", key=f"d{i}")
cap.release()
info.success("Fertig! Alle Highlights & Fehler-Analysen sind bereit!")