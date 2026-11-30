import streamlit as st
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO

st.set_page_config(page_title="CROWN VOLLEY AI", layout="wide")

bg = '<video autoplay muted loop playsinline style="position:fixed;right:0;bottom:0;min-width:100%;min-height:100%;z-index:-1;object-fit:cover;opacity:0.35;"><source src="https://mixkit.co" type="video/mp4"></video>'
css = '<style>.stApp{background:rgba(9,13,22,0.55)!important}.block-container{background:rgba(15,23,42,0.75);backdrop-filter:blur(8px);border-radius:18px;padding:24px;margin-top:16px;border:1px solid rgba(251,191,36,0.35)}.stButton>button{background:#f59e0b;color:#000;font-weight:900;border-radius:10px;width:100%;padding:12px}</style>'
st.markdown(bg + css, unsafe_allow_html=True)

st.title("CROWN VOLLEY AI")
st.caption("AUTO SLOW-MO | WINKEL-TRACKING | HD-BOOST | PRO-COACH")

with st.expander("🔥 Pro-Referenz Videos ansehen (Nishida, Grebennikov, Nikolov)"):
    c1, c2, c3 = st.columns(3)
    c1.caption("Jenia Grebennikov (Defense)")
    c1.video("https://www.youtube.com/watch?v=qE7nOuHoO6k")
    c2.caption("Yuji Nishida (Monster Spikes)")
    c2.video("https://www.youtube.com/watch?v=LCn0e3wwyNI")
    c3.caption("Simeon Nikolov (Best Plays)")
    c3.video("https://www.youtube.com/watch?v=7_usyvONKRs")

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
    return cv2.filter2D(kb, -1, np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]]))

def overlay(bild, kp):
    if len(kp) < 16:
        return bild
    kw = winkel(kp, kp, kp) if kp > 0 else 180
    aw = winkel(kp, kp, kp) if kp > 0 else 180
    if kp > 0:
        cv2.putText(bild, "Knie: " + str(int(kw)), (int(kp), int(kp)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if kp > 0:
        cv2.putText(bild, "Arm: " + str(int(aw)), (int(kp), int(kp)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    return bild
    pos = st.selectbox("Position:", ["Libero (Grebennikov)", "Diagonal/Aussen (Nishida)", "Zuspiel (Nikolov)", "Mittelblock"])
nr_txt = st.text_input("Trikotnummer:", value="12")
quali_on = st.checkbox("HD-Qualitaet hochdrehen", value=True)
slowmo_on = st.checkbox("Auto Slow-Mo + Winkel", value=True)
upload = st.file_uploader("Clip hochladen:", type=["mp4", "mov", "avi"])

if upload is not None:
    if "pfad" not in st.session_state or st.session_state.get("vn") != upload.name:
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tf.write(upload.read())
        st.session_state.pfad, st.session_state.vn = tf.name, upload.name
    vpfad = st.session_state.pfad
    cap = cv2.VideoCapture(vpfad)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dmin = max(1, int((total / fps) / 60))
    smin = st.number_input("Start Minute:", 0, dmin, 0)
    emin = st.number_input("Ende Minute:", 1, dmin + 1, min(3, dmin + 1))
    sframe = int(smin * 60 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, sframe)
    ret, bild0 = cap.read()
    cap.release()

    if ret:
        vor = hd_boost(bild0.copy()) if quali_on else bild0.copy()
        spieler = {}
        for r in model(vor, verbose=False):
            if r.boxes is not None:
                for idx, b in enumerate(r.boxes.xyxy.cpu().numpy()):
                    x1, y1, x2, y2 = map(int, b)
                    spieler[idx + 1] = (x1, y1, x2, y2)
                    cv2.rectangle(vor, (x1, y1), (x2, y2), (255, 200, 0), 3)
                    cv2.putText(vor, "Nr " + str(idx+1), (x1, max(30, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 0), 3)
        st.image(cv2.cvtColor(vor, cv2.COLOR_BGR2RGB), use_container_width=True)

        if spieler:
            nr = st.selectbox("Wer bist du (Trikot #" + nr_txt + ")?", list(spieler.keys()))
            if st.button("HIGHLIGHTS UND FEHLER ANALYSIEREN"):
                sb = spieler[nr]
                sz = ((sb[0]+sb[2])/2, (sb[1]+sb[3])/2)
                cap = cv2.VideoCapture(vpfad)
                cap.set(cv2.CAP_PROP_POS_FRAMES, sframe)
                eframe = int(emin * 60 * fps)
                zid, peaks, fehler, lh, af = None, [], [], None, sframe
                while cap.isOpened() and af < eframe:
                    ret, fr = cap.read()
                    if not ret:
                        break
                    af += 1
                    if af % 5 != 0:
                        continue
                    for r in model.track(fr, persist=True, verbose=False):
                        if r.boxes is None or r.boxes.id is None or r.keypoints is None:
                            continue
                        boxes, ids, kps = r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().numpy(), r.keypoints.xy.cpu().numpy()
                        if zid is None:
                            best = 999999
                            for b, tid in zip(boxes, ids):
                                d = np.hypot((b[0]+b[2])/2 - sz[0], (b[1]+b[3])/2 - sz[1])
                                if d < best:
                                    best, zid = d, tid
                        for b, tid, kp in zip(boxes, ids, kps):
                            if tid != zid or len(kp) < 16:
                                continue
                            kw = winkel(kp[11], kp[13], kp[15]) if kp[13][0] > 0 else 180
                            aw = winkel(kp[5], kp[7], kp[9]) if kp[7][0] > 0 else 180
                            tp = np.hypot(kp[11][0]-lh[0], kp[11][1]-lh[1]) if (kp[11][0] > 0 and lh) else 0
                            if kp[11][0] > 0:
                                lh = (kp[11][0], kp[11][1])
                            peak = ("Libero" in pos and (kw < 118 or tp > 22)) or ("Diagonal" in pos and aw > 148 and tp > 20) or ("Zuspiel" in pos and kw < 145) or ("Mittelblock" in pos and tp > 18)
                            if peak and (not peaks or (af - peaks[-1][0]) > int(fps * 6)):
                                peaks.append((af, kw, aw))
                            if "Libero" in pos and 145 < kw < 172 and tp > 8:
                                fehler.append("Zu aufrechte Abwehr (" + str(int(kw)) + " Grad) - tiefer in die Knie!")
                cap.release()
                if fehler:
                    st.warning("Fehler bei #" + nr_txt + ": " + fehler[0])
                for i, (pf, kw, aw) in enumerate(peaks):
                    cs, ce = max(0, pf - int(fps*2)), min(total-1, pf + int(fps*2))
                    ss, se = pf - int(fps*0.5), pf + int(fps*0.5)
                    outp = "clip_" + str(i+1) + ".mp4"
                    cap = cv2.VideoCapture(vpfad)
                    out = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (int(cap.get(3)), int(cap.get(4))))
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
                                    fb = overlay(fb, rs.keypoints.xy.cpu().numpy()[0])
                            for _ in range(3):
                                out.write(fb)
                        else:
                            out.write(fb)
                    out.release()
                    cap.release()
                    st.success("Highlight #" + str(i+1) + " fertig!")
                    with open(outp, "rb") as vf:
                        st.download_button("Highlight #" + str(i+1) + " laden", vf.read(), "Highlight_" + str(i+1) + ".mp4", "video/mp4", key="d" + str(i))
