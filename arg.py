import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tempfile
import os
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Glass • Speech Emotion", layout="wide", page_icon="🎧")

GLASS_CSS = """
<style>
:root{
  --bg1:#071021;
  --bg2:#0b1630;
  --glass: rgba(255,255,255,0.04);
  --accent:#2dd4bf;
  --muted:#9fb0c8;
}
html, body, [class*="css"] {
  background: linear-gradient(180deg, var(--bg1), var(--bg2)) !important;
  color: #eaf7ff;
}
.stApp > header { display: none; }
.glass {
  background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01));
  border-radius: 14px;
  padding: 16px;
  border: 1px solid rgba(255,255,255,0.06);
  backdrop-filter: blur(8px) saturate(120%);
  box-shadow: 0 6px 30px rgba(2,6,23,0.6);
}
.kpi {
  padding: 12px;
  border-radius: 10px;
  text-align: center;
  font-weight: 700;
}
.kpi-emotion { background: linear-gradient(90deg, rgba(45,212,191,0.06), rgba(45,212,191,0.02)); border:1px solid rgba(45,212,191,0.08);}
.kpi-stress { background: linear-gradient(90deg, rgba(99,102,241,0.06), rgba(99,102,241,0.02)); border:1px solid rgba(99,102,241,0.08);}
.small { color: var(--muted); font-size:13px; }
.btn-glass > button { background: linear-gradient(90deg,#2dd4bf33,#6366f133); color: #00111a; border-radius:8px; padding: 8px 12px; }
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)

MODEL_PATH = "crnn_emotion.h5"
LABEL_DICT = {0:'Neutral',1:'Happy',2:'Sad',3:'Angry',4:'Fear',5:'Calm',6:'Surprise',7:'Disgust'}
STRESS_MAP = {0:'Non-stress',1:'Non-stress',2:'Stress',3:'Stress',4:'Stress',5:'Non-stress',6:'Non-stress',7:'Stress'}
N_MFCC = 40
MAX_LEN = 200

model = None
model_loaded = False
if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
        model_loaded = True
    except Exception as e:
        st.sidebar.error("Model load error: " + str(e))
else:
    st.sidebar.info("Model not found. Place crnn_emotion.h5 to enable prediction.")


st.sidebar.markdown("<div class='glass'><strong>Controls</strong></div>", unsafe_allow_html=True)
sample_mode = st.sidebar.radio("Mode", ["Upload audio","Use example image (demo)"])
if sample_mode == "Use example image (demo)":
    EXAMPLE_IMG = "/mnt/data/56191975-1c1e-4387-bc09-f90b7fe4eea5.png"
else:
    EXAMPLE_IMG = ""


st.sidebar.markdown("", unsafe_allow_html=True)
show_all = st.sidebar.button("Show All Visuals")

def extract_and_pad(path, n_mfcc=N_MFCC, max_len=MAX_LEN):
    y, sr = librosa.load(path, sr=None, mono=True)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T
    if mfccs.shape[0] < max_len:
        pad = max_len - mfccs.shape[0]
        mfccs = np.pad(mfccs, ((0,pad),(0,0)), mode='constant')
    else:
        mfccs = mfccs[:max_len,:]
    return mfccs.T.reshape(1, n_mfcc, max_len, 1)

def predict_from_path(path):
    feats = extract_and_pad(path)
    preds = model.predict(feats)[0]
    idx = int(np.argmax(preds))
    return idx, preds

def fig_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(8,2))
    librosa.display.waveshow(y, sr=sr, alpha=0.9, ax=ax)
    ax.set(title="Waveform", xlabel="Time (s)")
    fig.tight_layout()
    return fig

def fig_mel(y, sr):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    fig, ax = plt.subplots(figsize=(8,3))
    img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', ax=ax)
    ax.set(title="Mel Spectrogram (dB)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig

def fig_mfcc(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    fig, ax = plt.subplots(figsize=(8,3))
    img = librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=ax)
    ax.set(title="MFCC")
    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    return fig

def fig_chroma(y, sr):
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    fig, ax = plt.subplots(figsize=(8,2))
    img = librosa.display.specshow(chroma, sr=sr, x_axis='time', y_axis='chroma', ax=ax)
    ax.set(title="Chroma")
    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    return fig

def fig_pitch(y, sr):
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
    except Exception:
        f0 = librosa.yin(y, fmin=50, fmax=700, sr=sr)
    times = librosa.times_like(f0, sr=sr)
    fig, ax = plt.subplots(figsize=(8,2))
    ax.plot(times, f0)
    ax.set(title="Pitch (F0) Contour", xlabel="Time (s)", ylabel="Hz")
    fig.tight_layout()
    return fig

def fig_hpss(y, sr):
    y_h, y_p = librosa.effects.hpss(y)
    fig, ax = plt.subplots(figsize=(8,2))
    librosa.display.waveshow(y_h, sr=sr, alpha=0.9, ax=ax, label='harmonic')
    librosa.display.waveshow(y_p, sr=sr, alpha=0.6, color='#9fb0c8', ax=ax, label='percussive')
    ax.legend()
    ax.set(title="Harmonic vs Percussive")
    fig.tight_layout()
    return fig

def fig_zcr(y, sr):
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=512)[0]
    times = librosa.frames_to_time(np.arange(len(zcr)), sr=sr, hop_length=512)
    fig, ax = plt.subplots(figsize=(8,2))
    ax.plot(times, zcr)
    ax.set(title="Zero Crossing Rate", xlabel="Time (s)")
    fig.tight_layout()
    return fig

def fig_rms(y, sr):
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
    fig, ax = plt.subplots(figsize=(8,2))
    ax.plot(times, rms)
    ax.set(title="RMS Energy", xlabel="Time (s)")
    fig.tight_layout()
    return fig

def fig_spectral(y, sr):
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    times = librosa.frames_to_time(np.arange(len(cent)), sr=sr, hop_length=512)
    fig, axs = plt.subplots(3,1, figsize=(8,5))
    axs[0].plot(times, cent); axs[0].set(title="Spectral Centroid")
    axs[1].plot(times, bw); axs[1].set(title="Spectral Bandwidth")
    axs[2].plot(times, roll); axs[2].set(title="Spectral Rolloff")
    fig.tight_layout()
    return fig

def fig_tempogram_tonnetz(y, sr):
    oenv = librosa.onset.onset_strength(y=y, sr=sr)
    temp = librosa.feature.tempogram(onset_envelope=oenv, sr=sr)
    ton = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    fig, axs = plt.subplots(2,1, figsize=(8,5))
    img = librosa.display.specshow(temp, sr=sr, hop_length=512, x_axis='time', y_axis='tempo', ax=axs[0]); axs[0].set(title="Tempogram")
    img2 = librosa.display.specshow(ton, sr=sr, x_axis='time', ax=axs[1]); axs[1].set(title="Tonnetz")
    fig.tight_layout()
    return fig

def fig_prob_bar(probs):
    fig, ax = plt.subplots(figsize=(8,2))
    labels = [LABEL_DICT[i] for i in range(len(LABEL_DICT))]
    ax.bar(labels, probs, color='#8be9fd')
    ax.set_ylim(0,1)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    for i,p in enumerate(probs):
        ax.text(i, p+0.02, f"{p:.2f}", ha='center', color='white')
    fig.tight_layout()
    return fig

def fig_prob_pie(probs):
    fig, ax = plt.subplots(figsize=(4,4))
    labels = [LABEL_DICT[i] for i in range(len(LABEL_DICT))]
    ax.pie(probs, labels=labels, autopct='%1.1f%%', startangle=90)
    return fig

st.markdown("<div class='glass' style='margin-bottom:12px'><h2 style='margin:6px 0 0 0'>Glass • Speech Emotion Analyzer</h2><div class='small'>Premium UI • Glassmorphism + minimal neon accents</div></div>", unsafe_allow_html=True)

left, right = st.columns([1.1,2])

with left:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload WAV", type=["wav"])
    if EXAMPLE_IMG:
        st.image(EXAMPLE_IMG, caption="Example (demo asset)", use_column_width=True)
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
            tf.write(uploaded_file.read())
            audio_path = tf.name
            st.audio(audio_path)
    else:
        audio_path = None
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    if audio_path:
        y, sr = librosa.load(audio_path, sr=None)
        st.subheader("Overview")
        idx, preds = (None, None)
        if model_loaded:
            idx, preds = predict_from_path(audio_path)
            st.markdown(f"<div class='kpi kpi-emotion'>Emotion: <span style='color:var(--accent)'> {LABEL_DICT[idx]}</span></div>", unsafe_allow_html=True)
            st.markdown(f"<div class='kpi kpi-stress'>Stress: <span style='color:var(--accent)'> {STRESS_MAP[idx]}</span></div>", unsafe_allow_html=True)
        st.write("Explore visual tabs:")
        tabs = st.tabs(["Waveform","Spectrograms","MFCC & Chroma","Pitch & HPSS","Spectral Features","Prediction"])
        with tabs[0]:
            st.pyplot(fig_waveform(y, sr))
        with tabs[1]:
            st.pyplot(fig_mel(y, sr))
            st.pyplot(fig_spectral(y, sr))
        with tabs[2]:
            st.pyplot(fig_mfcc(y, sr))
            st.pyplot(fig_chroma(y, sr))
        with tabs[3]:
            st.pyplot(fig_pitch(y, sr))
            st.pyplot(fig_hpss(y, sr))
        with tabs[4]:
            st.pyplot(fig_zcr(y, sr))
            st.pyplot(fig_rms(y, sr))
            st.pyplot(fig_tempogram_tonnetz(y, sr))
        with tabs[5]:
            if model_loaded:
                st.pyplot(fig_prob_bar(preds))
                st.pyplot(fig_prob_pie(preds))
            else:
                st.info("Model not loaded. Only visualizations shown.")
    else:
        st.markdown("<div class='small' style='padding:12px'>Upload a WAV file on the left to begin analysis or set EXAMPLE_IMG in sidebar.</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
