import os, random, tempfile
from io import BytesIO
import numpy as np, pandas as pd, mne
import streamlit as st
import matplotlib.pyplot as plt

mne.set_log_level("ERROR")
FS, N = 256, 1024
EEG = {'FP1','FP2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T7','T8','P7','P8',
       'FZ','CZ','PZ','OZ','FPZ','FC1','FC2','FC5','FC6','CP1','CP2','CP5','CP6',
       'AF3','AF4','PO3','PO4','FCZ','CPZ','POZ'}
AL = {'T3':'T7','T4':'T8','T5':'P7','T6':'P8'}
RL = ["Clean","R1 Amplitude","R2 Flat","R3A Theta>Alpha","R3B Frontal theta",
      "R4A Alpha absent","R4B Alpha dropout","R5 Microsleep","R6 Muscle"]
BANDS = {"Delta":(.5,4),"Theta":(4,8),"Alpha":(8,13),"Beta":(13,30)}
# key, label, expected direction after yoga (1 up, -1 down, 0 neutral)
PR = [("AbsDelta","Absolute delta",-1),("AbsTheta","Absolute theta",-1),
      ("AbsAlpha","Absolute alpha",1),("AbsBeta","Absolute beta",0),
      ("RelDelta","Relative delta",-1),("RelTheta","Relative theta",-1),
      ("RelAlpha_G","Relative alpha (global)",1),("RelAlpha_P","Relative alpha (posterior)",1),
      ("RelAlpha_F","Relative alpha (frontal)",1),("TA_G","Theta/alpha (global)",-1),
      ("TA_P","Theta/alpha (posterior)",-1),("TA_F","Theta/alpha (frontal)",-1),
      ("DA_G","Delta/alpha (global)",-1),("PAF_G","Peak alpha freq (global)",1),
      ("PAF_P","Peak alpha freq (posterior)",1),("SEF95","Spectral edge freq 95%",0)]

def psd(x):
    n = x.shape[-1]
    return (np.abs(np.fft.rfft(x*np.hanning(n), axis=-1))**2/(FS*n),
            np.fft.rfftfreq(n, 1/FS))

def bp(P, fr, lo, hi, ix):
    m = (fr >= lo) & (fr <= hi)
    return P[..., ix, :][..., m].mean(axis=(-2, -1))

def load(f, avg):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rec.edf")
        with open(p, "wb") as w: w.write(f.getbuffer())
        return _load(p, avg)

def _load(p, avg):
    raw = mne.io.read_raw_edf(p, preload=True)
    nm, used, i, c = {}, set(), 0, raw.ch_names
    while i < len(c):
        n = c[i].upper().replace("EEG ","").replace("-REF","").replace("-LE","").strip()
        n = AL.get(n, n)
        if n in EEG and n not in used:
            nm[c[i]] = n; used.add(n)
        i += 1
    if len(nm) < 3:
        raise ValueError("No standard EEG channels found in this file")
    raw.pick(list(nm)); raw.rename_channels(nm)
    if raw.info["sfreq"] != FS: raw.resample(FS)
    raw.filter(1., 45.); raw.notch_filter(50.)
    if avg: raw.set_eeg_reference("average", projection=False)
    if raw.times[-1] < 40: raise ValueError("Recording shorter than 40 s")
    raw.crop(tmin=30.)
    return raw.get_data()*1e6, list(raw.ch_names)

def base(X, ch, th, o, g):
    def pick(a, b):
        out, i = [], a
        while i + N <= min(b, X.shape[1]) and len(out) < 5:
            p = X[:, i:i+N]
            if np.abs(p).max() <= th: out.append(p)
            i += N
        return out
    s, fl = pick(0, 60*FS), None
    if len(s) < 5:
        s2 = pick(60*FS, 120*FS)
        if len(s2) >= 5: s = s2
        else:
            fl = "Baseline unstable"
            s = s2 if len(s2) > len(s) else s
    if not s: return None, None, "Baseline failed"
    P, fr = psd(np.stack(s))
    aa = bp(P, fr, 8, 13, o).mean() if o else None
    gb = bp(P, fr, 30, 45, g).mean() if g else None
    return aa, gb, fl

def rej(e, th, aa, gb, o, f, g):
    if np.abs(e).max() > th: return 1
    s = e.reshape(e.shape[0], 4, FS).transpose(1, 0, 2)
    if (np.abs(s).max(axis=(1, 2)) < .5).sum() > 2: return 2
    P1, f1 = psd(s); P, fr = psd(e)
    if o:
        to, ao = bp(P1, f1, 4, 8, o), bp(P1, f1, 8, 13, o)
        if (to > ao).sum() > 2: return 3
    if f:
        a = bp(P, fr, 8, 13, f)
        if a > 0 and bp(P, fr, 4, 8, f)/a > 1: return 4
    if o and aa:
        if (ao < aa/2).sum() > 2: return 5
        if bp(P, fr, 8, 13, o) < .6*aa: return 6
    if o:
        r = m = i = 0
        while i < 4:
            r = r + 1 if to[i] > ao[i] else 0
            m = max(m, r); i += 1
        if m >= 3: return 7
    if g and gb and bp(P, fr, 30, 45, g) > 3*gb: return 8
    return 0

def spec(Pm, fr, ch):
    df = fr[1] - fr[0]
    ii = lambda L: [ch.index(c) for c in L if c in ch]
    G, Po, Fr, O = list(range(len(ch))), ii(["O1","O2","P3","P4"]), ii(["F3","F4","FZ"]), ii(["O1","O2"])
    def pw(I, lo, hi):
        if not I: return np.nan
        m = (fr >= lo) & (fr < hi)
        return Pm[I][:, m].sum()/len(I)*df
    def rel(I, k): return pw(I, *BANDS[k])/pw(I, .5, 45.1)
    def paf(I):
        if not I: return np.nan
        m = (fr >= 8) & (fr <= 13); p = Pm[I][:, m].mean(0)
        return (fr[m]*p).sum()/p.sum()
    m = (fr >= .5) & (fr <= 45); c = np.cumsum(Pm[G][:, m].mean(0))
    sef = fr[m][min(np.searchsorted(c, .95*c[-1]), m.sum()-1)]
    return {"AbsDelta": pw(G,*BANDS["Delta"]), "AbsTheta": pw(G,*BANDS["Theta"]),
            "AbsAlpha": pw(G,*BANDS["Alpha"]), "AbsBeta": pw(G,*BANDS["Beta"]),
            "RelDelta": rel(G,"Delta"), "RelTheta": rel(G,"Theta"),
            "RelAlpha_G": rel(G,"Alpha"), "RelBeta": rel(G,"Beta"),
            "RelAlpha_P": rel(Po,"Alpha"), "RelAlpha_F": rel(Fr,"Alpha"),
            "TA_G": pw(G,4,8)/pw(G,8,13), "TA_P": pw(Po,4,8)/pw(Po,8,13),
            "TA_F": pw(Fr,4,8)/pw(Fr,8,13), "DA_G": pw(G,.5,4)/pw(G,8,13),
            "PAF_G": paf(G), "PAF_P": paf(O), "SEF95": sef}

def run(f, th, ne, avg, seed):
    X, ch = load(f, avg)
    n = X.shape[1]//N
    ii = lambda L: [ch.index(c) for c in L if c in ch]
    o, fz, g = ii(["O1","O2"]), ii(["FZ","F3","F4"]), ii(["T7","T8","F7","F8"])
    aa, gb, fl = base(X, ch, th, o, g)
    cnt, ok, i = np.zeros(9, int), [], 0
    while i < n:
        e = X[:, i*N:(i+1)*N]; r = rej(e, th, aa, gb, o, fz, g); cnt[r] += 1
        if r == 0: ok.append(e)
        i += 1
    nc, notes = len(ok), ([fl] if fl else [])
    for c in ("O1","O2","FZ"):
        if c not in ch: notes.append(f"Missing {c}")
    mx = np.abs(X[:, :n*N].reshape(len(ch), n, N)).max(axis=(0, 2))
    surv = {t: int((mx <= t).sum()) for t in (100,150,200,300,500)}
    if nc >= ne: sel, s = random.Random(seed).sample(ok, ne), "Include"
    elif nc >= 20: sel, s = ok, "Borderline"; notes.append("Fewer clean epochs than target")
    else: sel, s = [], "Exclude"; notes.append("Fewer than 20 clean epochs")
    out = dict(ch=ch, n=n, cnt=cnt, nc=nc, used=len(sel), status=s, notes=notes,
               surv=surv, dur=X.shape[1]/FS + 30, p=None, psd=None, fr=None)
    if sel:
        P, fr = psd(np.stack(sel)); Pm = P.mean(0)
        out.update(p=spec(Pm, fr, ch), psd=Pm.mean(0), fr=fr)
    return out

def table(A, B):
    r, i = [], 0
    while i < len(PR):
        k, lb, d = PR[i]; a, b = A["p"][k], B["p"][k]; c = b - a
        pc = c/abs(a)*100 if a else np.nan
        v = ("N/A" if np.isnan(c) else "Neutral" if d == 0 else
             "Expected direction" if np.sign(c) == d else "Opposite")
        r.append({"Parameter": lb, "Pre": a, "Post": b, "Change": c, "% change": pc, "Result": v})
        i += 1
    return pd.DataFrame(r)

def summary(pid, A, B, T):
    def q(x, nm):
        return (f"{nm} recording ({x['dur']:.0f} s): {x['n']} four-second epochs, "
                f"{x['n']-x['nc']} rejected, {x['nc']} clean, {x['used']} used ({x['status']}).")
    d = T[T.Result != "Neutral"]
    ne, no = (d.Result == "Expected direction").sum(), (d.Result == "Opposite").sum()
    def g(lb):
        r = T[T.Parameter == lb].iloc[0]
        return f"{lb.lower()} went from {r.Pre:.4g} to {r.Post:.4g} ({r['% change']:+.1f}%)"
    return (f"Patient {pid}. {q(A,'Pre')} {q(B,'Post')} After the intervention, "
            f"{g('Relative alpha (global)')}, {g('Theta/alpha (global)')}, and "
            f"{g('Peak alpha freq (global)')}. Of {len(d)} directional parameters, {ne} moved in the "
            f"expected direction (alpha up, theta/delta and their ratios down, peak alpha frequency up) "
            f"and {no} moved opposite. This is a descriptive single-patient comparison; it does not "
            f"establish a treatment effect.")

# ---------------------------- UI ----------------------------
st.set_page_config(page_title="EEG Pre/Post Yoga Analysis", layout="wide")
st.title("EEG spectral analysis: pre vs post yoga")
st.caption("Upload one patient's pre and post EDF recordings. Processing runs on the server.")
st.warning("Clinical data: run this app locally or on a private server. Use anonymised IDs only.")

sb = st.sidebar
sb.header("Settings")
th = sb.number_input("Amplitude threshold (µV)", 50, 1000, 100, 10)
ne = sb.number_input("Target clean epochs", 20, 60, 30)
avg = sb.checkbox("Average reference (confirm with Dr. Manya)", False)
seed = sb.number_input("Random seed", 0, 9999, 42)

c1, c2 = st.columns(2)
fa = c1.file_uploader("Pre-yoga EDF", type=["edf"])
fb = c2.file_uploader("Post-yoga EDF", type=["edf"])
pid = st.text_input("Patient ID (anonymised)", "Sub01")

if st.button("Run analysis", type="primary", disabled=not (fa and fb)):
    try:
        with st.spinner("Processing pre recording..."): A = run(fa, th, ne, avg, seed)
        with st.spinner("Processing post recording..."): B = run(fb, th, ne, avg, seed)
        st.session_state["res"] = (A, B, pid)
    except Exception as ex:
        st.session_state.pop("res", None)
        st.error(f"Could not process the files: {ex}")

if "res" in st.session_state:
    A, B, pid = st.session_state["res"]
    st.header("1. Quality control")
    q1, q2 = st.columns(2)
    for col, x, nm in ((q1, A, "Pre"), (q2, B, "Post")):
        col.subheader(f"{nm}: {x['status']}")
        col.write(f"Channels used: {len(x['ch'])} ({', '.join(x['ch'])})")
        col.metric("Clean / total epochs", f"{x['nc']} / {x['n']}")
        col.metric("Epochs used", x["used"])
        if x["notes"]: col.info("; ".join(x["notes"]))

    rj = pd.DataFrame({"Rule": RL[1:], "Pre": A["cnt"][1:], "Post": B["cnt"][1:]})
    if A["p"] is None or B["p"] is None:
        st.error("At least one recording has too few clean epochs, so no comparison is possible.")
        st.write("Epochs that would survive at each amplitude threshold:")
        st.dataframe(pd.DataFrame({"Threshold (µV)": list(A["surv"]), "Pre": list(A["surv"].values()),
                                   "Post": list(B["surv"].values())}), hide_index=True)
        st.write("Try a higher threshold or average reference in the sidebar, after agreeing it with the clinician.")
        st.bar_chart(rj.set_index("Rule"))
        st.stop()

    T = table(A, B)
    st.header("2. Pre vs post comparison")
    st.dataframe(T.style.format({"Pre":"{:.4g}","Post":"{:.4g}","Change":"{:+.4g}","% change":"{:+.1f}%"})
                 .map(lambda v: "background-color:#d6f5e0" if v=="Expected direction" else
                      "background-color:#fbdcdc" if v=="Opposite" else "", subset=["Result"]),
                 hide_index=True, use_container_width=True)

    st.header("3. Graphs")
    g1, g2 = st.columns(2)
    f1, a1 = plt.subplots(figsize=(6, 4))
    a1.plot(A["fr"], A["psd"], label="Pre", color="#5B8DB8"); a1.plot(B["fr"], B["psd"], label="Post", color="#4CAF82")
    a1.axvspan(8, 13, alpha=.12, color="orange"); a1.set_xlim(.5, 45); a1.set_yscale("log")
    a1.set_xlabel("Frequency (Hz)"); a1.set_ylabel("Power (µV²/Hz)"); a1.set_title("Mean power spectrum"); a1.legend()
    g1.pyplot(f1)

    f2, a2 = plt.subplots(figsize=(6, 4))
    ks, lb, i = ["RelDelta","RelTheta","RelAlpha_G","RelBeta"], ["Delta","Theta","Alpha","Beta"], 0
    x = np.arange(4)
    a2.bar(x-.2, [A["p"][k] for k in ks], .4, label="Pre", color="#5B8DB8")
    a2.bar(x+.2, [B["p"][k] for k in ks], .4, label="Post", color="#4CAF82")
    a2.set_xticks(x); a2.set_xticklabels(lb); a2.set_ylabel("Relative power"); a2.set_title("Relative band power"); a2.legend()
    g2.pyplot(f2)

    g3, g4 = st.columns(2)
    D = T.dropna(subset=["% change"])
    f3, a3 = plt.subplots(figsize=(6, 5))
    cl = D.Result.map({"Expected direction":"#27ae60","Opposite":"#e74c3c"}).fillna("#95a5a6")
    a3.barh(D.Parameter, D["% change"], color=cl); a3.axvline(0, color="k", lw=1)
    a3.invert_yaxis(); a3.set_xlabel("% change (post vs pre)"); a3.set_title("Change per parameter")
    g3.pyplot(f3)

    f4, a4 = plt.subplots(figsize=(6, 5))
    y = np.arange(len(rj))
    a4.barh(y-.2, rj.Pre, .4, label="Pre", color="#5B8DB8"); a4.barh(y+.2, rj.Post, .4, label="Post", color="#4CAF82")
    a4.set_yticks(y); a4.set_yticklabels(rj.Rule); a4.invert_yaxis(); a4.set_xlabel("Epochs rejected")
    a4.set_title("Rejections by rule"); a4.legend()
    g4.pyplot(f4)

    st.header("4. Patient summary")
    txt = summary(pid, A, B, T)
    st.write(txt)

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        T.to_excel(w, "Comparison", index=False); rj.to_excel(w, "Rejections", index=False)
    d1, d2 = st.columns(2)
    d1.download_button("Download results (Excel)", buf.getvalue(), f"{pid}_results.xlsx")
    d2.download_button("Download summary (text)", txt, f"{pid}_summary.txt")
