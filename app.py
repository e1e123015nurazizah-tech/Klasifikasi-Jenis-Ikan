import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import models, transforms

BASE = Path(__file__).parent
HASIL = BASE / "hasil"
MODEL_DIR = BASE / "model"
ASET = BASE / "aset"
EKSTENSI = (".jpg", ".jpeg", ".png", ".webp", ".jfif")

CONFIG = {"classes": ["Ruma-Ruma", "Layang", "Cakalang"], "image_size": 224,
          "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "pad_fill": [123, 116, 103]}
if (MODEL_DIR / "model_config.json").exists():
    CONFIG = json.loads((MODEL_DIR / "model_config.json").read_text(encoding="utf-8"))
CLASSES = CONFIG["classes"]
NAMA_MODEL = {"ViT-B/16": ("ViT_B16_best.pth", "vit"), "ResNet50": ("ResNet50_best.pth", "resnet50")}

# Untuk deploy online: file .pth terlalu besar untuk repo GitHub biasa (batas 100 MB per file).
# Unggah ke GitHub Releases, lalu isi link unduhannya di sini. Biarkan "" jika file .pth ada di folder model.
MODEL_URL = {
    "ViT-B/16": "https://github.com/e1e123015nurazizah-tech/Klasifikasi-Jenis-Ikan/releases/download/v1.0/ViT_B16_best.pth",
    "ResNet50": "https://github.com/e1e123015nurazizah-tech/Klasifikasi-Jenis-Ikan/releases/download/v1.0/ResNet50_best.pth",
}


def model_tersedia(nama):
    return (MODEL_DIR / NAMA_MODEL[nama][0]).exists() or bool(MODEL_URL.get(nama))


def jalur_model(nama):
    """Kembalikan path file model; unduh dulu dari MODEL_URL jika belum ada di disk."""
    path = MODEL_DIR / NAMA_MODEL[nama][0]
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        sementara = path.with_suffix(".unduhan")
        urllib.request.urlretrieve(MODEL_URL[nama], sementara)
        sementara.replace(path)
    return path


# =====================================================================
# Preprocessing (sama dengan notebook)
# =====================================================================
def auto_portrait(img):
    return img.rotate(90, expand=True) if img.width > img.height else img


def resize_pad(img):
    size = CONFIG["image_size"]
    s = size / max(img.size)
    nw, nh = max(1, round(img.width * s)), max(1, round(img.height * s))
    canvas = Image.new("RGB", (size, size), tuple(CONFIG["pad_fill"]))
    canvas.paste(img.resize((nw, nh), Image.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
    return canvas


def preprocess(img):
    padded = resize_pad(auto_portrait(img))
    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CONFIG["mean"], CONFIG["std"])])
    return padded, to_tensor(padded).unsqueeze(0)


# =====================================================================
# Model
# =====================================================================
@st.cache_resource(show_spinner="Memuat model...")
def muat_model(nama):
    if nama == "ViT-B/16":
        model = models.vit_b_16(weights=None, image_size=CONFIG["image_size"])
        model.heads.head = torch.nn.Linear(model.heads.head.in_features, len(CLASSES))
    else:
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    state = torch.load(jalur_model(nama), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def prediksi(model, x):
    with torch.no_grad():
        return torch.softmax(model(x), 1)[0].numpy()


def attention_rollout(model, x):
    maps, hooks = [], []

    def pre(module, args, kwargs):
        kwargs["need_weights"] = True
        return args, kwargs

    def post(module, args, out):
        maps.append(out[1].detach())

    try:
        for blk in model.encoder.layers:
            hooks.append(blk.self_attention.register_forward_pre_hook(pre, with_kwargs=True))
            hooks.append(blk.self_attention.register_forward_hook(post))
        with torch.no_grad():
            model(x)
    finally:
        for h in hooks:
            h.remove()

    eye = torch.eye(maps[0].shape[-1])
    r = eye
    for a in maps:
        a = a[0] + eye
        r = (a / a.sum(-1, keepdim=True)) @ r
    n = int((r.shape[0] - 1) ** 0.5)
    heat = r[0, 1:].reshape(1, 1, n, n)
    heat = torch.nn.functional.interpolate(heat, size=x.shape[-2:], mode="bilinear")[0, 0].numpy()
    return (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)


def overlay(img, heat, alpha=0.45):
    warna = colormaps["jet"](heat)[..., :3] * 255
    return Image.fromarray(((1 - alpha) * np.asarray(img) + alpha * warna).astype(np.uint8))


# =====================================================================
# Data hasil
# =====================================================================
def baca_csv(nama):
    path = HASIL / nama
    return pd.read_csv(path) if path.exists() else None


def hasil_test():
    data = {n: baca_csv(f"prediksi_test_{k}.csv") for n, (_, k) in NAMA_MODEL.items()}
    return {n: d for n, d in data.items() if d is not None}


def metrik_kelas(d):
    cm = pd.crosstab(d["class_name"], d["prediksi"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    tp = np.diag(cm.values).astype(float)
    presisi = tp / np.maximum(cm.sum(axis=0).values, 1)
    recall = tp / np.maximum(cm.sum(axis=1).values, 1)
    f1 = 2 * presisi * recall / np.maximum(presisi + recall, 1e-9)
    tabel = pd.DataFrame({"Precision": presisi, "Recall": recall, "F1": f1, "Jumlah": cm.sum(axis=1).values}, index=CLASSES)
    return cm, tabel


# =====================================================================
# Foto ikan (folder aset)
# =====================================================================
def slug(kelas):
    return kelas.lower().replace(" ", "-")


def foto_utama(kelas):
    for e in EKSTENSI:
        p = ASET / "ikan" / f"{slug(kelas)}{e}"
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def siapkan_foto(path, w, h, mtime):
    img = Image.open(path)
    img.draft("RGB", (w * 2, h * 2))  # JPEG: dibaca langsung dalam ukuran kecil supaya hemat memori
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.contain(img, (w, h), Image.LANCZOS)  # seluruh ikan terlihat, tidak dipotong
    kanvas = Image.new("RGB", (w, h), "#EEF2F6")
    kanvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return kanvas


def buka_gambar(f, maks=1600):
    """Buka foto unggahan dengan aman: foto beresolusi sangat besar diperkecil saat dibaca."""
    img = Image.open(f)
    img.draft("RGB", (maks, maks))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((maks, maks), Image.LANCZOS)
    return img


@st.cache_data(show_spinner=False)
def placeholder(kelas, w, h):
    img = Image.new("RGB", (w, h), "#E2E8F0")
    d = ImageDraw.Draw(img)
    try:
        besar, kecil = ImageFont.load_default(size=h // 8), ImageFont.load_default(size=h // 16)
    except TypeError:
        besar = kecil = ImageFont.load_default()
    d.text((w / 2, h / 2 - h / 24), kelas, fill="#475569", font=besar, anchor="mm")
    d.text((w / 2, h / 2 + h / 10), "foto belum diisi", fill="#64748B", font=kecil, anchor="mm")
    return img


def tampil_foto(kelas, path, w=800, h=600):
    if path is None:
        return placeholder(kelas, w, h)
    try:
        return siapkan_foto(str(path), w, h, path.stat().st_mtime)
    except (MemoryError, OSError, Image.DecompressionBombError):
        return placeholder(kelas, w, h)


# =====================================================================
# Identitas tampilan
# =====================================================================
WARNA = {"Ruma-Ruma": "#0D9488", "Layang": "#D97706", "Cakalang": "#6D28D9"}
WARNA_MODEL = {"ViT-B/16": "#2563EB", "ResNet50": "#94A3B8"}

SPESIES = {
    "Ruma-Ruma": ("Rastrelliger spp.", "Kembung",
                  ["Badan agak pipih dan lebih tinggi", "Punggung kehijauan dengan corak gelap",
                   "Ada beberapa sirip kecil (finlet) di dekat ekor"]),
    "Layang": ("Decapterus spp.", "Scad",
               ["Badan ramping dan bulat memanjang", "Sisik keras (skut) di garis sisi bagian belakang",
                "Pada beberapa jenis, ekornya kekuningan atau kemerahan"]),
    "Cakalang": ("Katsuwonus pelamis", "Skipjack tuna",
                 ["Badan gempal berbentuk torpedo", "Garis-garis gelap memanjang di sisi perut",
                  "Punggung biru tua keunguan"]),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400;0,500;0,600;1,400&display=swap');
.stApp { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Inter', 'Segoe UI', sans-serif; font-weight: 600; letter-spacing: -0.01em; }
.block-container { max-width: 1200px; padding: 2.2rem 2rem 4rem; }
[data-testid="stAppDeployButton"], .stDeployButton { display: none; }

/* kepala halaman */
.kepala { padding: 0 0 1.3rem; margin-bottom: .5rem; border-bottom: 1px solid #E2E8F0; }
.kepala .kicker { font-size: .75rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase; color: #2563EB; margin-bottom: .5rem; }
.stApp .kepala h1 { font-size: 1.85rem; margin: 0; padding: 0; color: #0F172A; letter-spacing: -0.02em; line-height: 1.25; }
.stApp .kepala p { color: #475569; font-size: 1rem; max-width: 72ch; margin: .5rem 0 0; line-height: 1.6; }

/* judul bagian */
.bagian { margin: 2rem 0 .9rem; }
.stApp .bagian h2 { margin: 0; padding: 0; font-size: 1.1rem; line-height: 1.3; color: #0F172A; }
.bagian p { margin: .25rem 0 0; color: #64748B; font-size: .9rem; }

/* sidebar */
[data-testid="stSidebar"] { background: #0F172A; border-right: 1px solid #1E293B; }
[data-testid="stSidebarNav"] { padding-top: 0; }
[data-testid="stSidebarNav"]::before { content: "Identifikasi Ikan"; display: block; font-size: 1.1rem; font-weight: 600;
    color: #F8FAFC; padding: 1.4rem 1.2rem .15rem; letter-spacing: -0.01em; }
[data-testid="stSidebarNav"]::after { content: "Klasifikasi ViT-B/16 dan ResNet50"; display: block; font-size: .8rem; color: #94A3B8;
    padding: 0 1.2rem 1.2rem; margin-bottom: .8rem; border-bottom: 1px solid #1E293B; }
[data-testid="stSidebarNavLink"] { padding: .6rem .9rem; margin: 0 .6rem 2px; border-radius: 6px; gap: .7rem; }
[data-testid="stSidebarNavLink"], [data-testid="stSidebarNavLink"] span { color: #CBD5E1; font-size: .97rem; font-weight: 400; }
[data-testid="stSidebarNavLink"]:hover { background: #1E293B; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: #1E293B; box-shadow: inset 3px 0 0 #3B82F6; }
[data-testid="stSidebarNavLink"][aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] span { color: #fff; font-weight: 500; }
.info-side { margin: 1rem .6rem 0; padding: .8rem .9rem; border: 1px solid #1E293B; border-radius: 6px; font-size: .85rem; line-height: 1.7; color: #CBD5E1; }
.info-side .judul { font-size: .7rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase; color: #94A3B8; margin-bottom: .2rem; }
.info-side .titik { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 8px; }

/* kartu jenis */
.jenis .nama { display: flex; align-items: center; gap: .5rem; font-size: 1.1rem; font-weight: 600; line-height: 1.3; margin-top: .2rem; }
.jenis .nama i, .putusan .nama i, .kartu-model h3 i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; background: var(--w); flex: none; }
.jenis .latin { font-style: italic; color: #64748B; font-size: .88rem; margin: .15rem 0 .7rem; }
.jenis ul { margin: 0 0 .7rem; padding-left: 1.1rem; min-height: 6.8rem; }
.jenis li { margin-bottom: .25rem; font-size: .9rem; color: #334155; }
.batang { margin-top: .6rem; font-size: .82rem; color: #475569; }
.batang .isi { display: flex; justify-content: space-between; }
.batang .jalur { height: 6px; border-radius: 3px; background: #E2E8F0; margin-top: 4px; }
.batang .jalur span { display: block; height: 100%; border-radius: 3px; }

/* langkah */
.langkah { border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem 1.1rem; height: 100%; background: #F8FAFC; }
.langkah .no { font-size: .72rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase; color: #2563EB; margin-bottom: .45rem; }
.langkah .jdl { font-weight: 600; font-size: 1rem; margin-bottom: .25rem; color: #0F172A; }
.langkah .isi { font-size: .9rem; color: #475569; line-height: 1.55; }

/* putusan model di halaman uji */
.putusan { border: 1px solid #E2E8F0; background: #fff; padding: .75rem 1rem; margin-bottom: .5rem; border-radius: 8px; }
.putusan .model { font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: #64748B; }
.putusan .nama { display: flex; align-items: center; gap: .5rem; font-size: 1.4rem; font-weight: 600; line-height: 1.35; color: #0F172A; }
.putusan .nilai { font-size: .9rem; color: #475569; }

/* kartu model di halaman metode */
.kartu-model { border: 1px solid #E2E8F0; border-radius: 8px; padding: 1.1rem 1.2rem; background: #F8FAFC; height: 100%; }
.kartu-model h3 { display: flex; align-items: center; gap: .5rem; margin: 0 0 .4rem; padding: 0; font-size: 1.05rem; }
.kartu-model p { margin: 0; line-height: 1.6; font-size: .93rem; color: #475569; }

.stImage img { border-radius: 6px; }
[data-testid="stMetric"] { border-radius: 8px; background: #F8FAFC; }
</style>
"""


# =====================================================================
# Komponen tampilan
# =====================================================================
def kepala(judul, isi):
    st.html(f'<div class="kepala"><div class="kicker">Klasifikasi ikan pelagis</div><h1>{judul}</h1><p>{isi}</p></div>')


def bagian(judul, sub=None):
    keterangan = f"<p>{sub}</p>" if sub else ""
    st.html(f'<div class="bagian"><h2>{judul}</h2>{keterangan}</div>')


def batang(label, nilai, warna, teks):
    return (f'<div class="batang"><div class="isi"><span>{label}</span><span>{teks}</span></div>'
            f'<div class="jalur"><span style="width:{max(0, min(nilai, 1)) * 100:.1f}%;background:{warna}"></span></div></div>')


def rapikan(fig, tinggi=300):
    fig.update_layout(height=tinggi, margin=dict(l=0, r=0, t=30, b=0), legend_title_text="",
                      legend=dict(orientation="h", y=-0.2), font_family="Inter", template="plotly_white")
    return fig


def grafik_probabilitas(prob):
    fig = go.Figure(go.Bar(x=prob, y=CLASSES, orientation="h", marker_color=[WARNA.get(c, "#888") for c in CLASSES],
                           text=[f"{p:.1%}" for p in prob], textposition="auto", hoverinfo="skip"))
    fig.update_xaxes(range=[0, 1], visible=False)
    fig.update_yaxes(autorange="reversed")
    return rapikan(fig, 140).update_layout(margin=dict(t=0))


# =====================================================================
# Halaman
# =====================================================================
def halaman_beranda():
    kepala("Identifikasi ikan pelagis", "Kenali ruma-ruma, layang, dan cakalang dari sebuah foto, "
           "lalu bandingkan jawaban dua model: Vision Transformer (ViT-B/16) dan ResNet50.")
    data = hasil_test()

    # --- ringkasan angka ---
    bagian("Ringkasan", "Hasil kedua model pada foto test, yaitu foto yang tidak dipakai saat training.")
    if data:
        kolom = st.columns(len(data) + 1)
        for col, (nama, d) in zip(kolom, data.items()):
            benar = int((d["class_name"] == d["prediksi"]).sum())
            col.metric(f"Akurasi {nama}", f"{benar / len(d):.1%}", border=True)
            col.caption(f"{benar} dari {len(d)} foto dijawab benar.")
        total = len(next(iter(data.values())))
        kolom[-1].metric("Foto test", f"{total}", border=True)
        kolom[-1].caption(f"Dibagi ke {len(CLASSES)} jenis ikan.")
    else:
        st.info("Angka akurasi muncul setelah file prediksi_test_*.csv disalin ke folder hasil.")

    # --- tiga jenis ---
    bagian("Tiga jenis yang dikenali", "Foto dan ciri umum untuk membantu pemeriksaan manual.")
    for col, kelas in zip(st.columns(3, gap="medium"), CLASSES):
        latin, lain, ciri = SPESIES.get(kelas, ("", "", []))
        warna = WARNA.get(kelas, "#888")
        with col.container(border=True):
            st.image(tampil_foto(kelas, foto_utama(kelas)), width="stretch")
            butir = "".join(f"<li>{c}</li>" for c in ciri)
            recall = ""
            for nama, d in data.items():
                baris = d[d["class_name"] == kelas]
                if len(baris):
                    n = int((baris["prediksi"] == kelas).sum())
                    recall += batang(nama, n / len(baris), WARNA_MODEL.get(nama, "#888"), f"{n}/{len(baris)} dikenali")
            st.html(f'<div class="jenis" style="--w:{warna}">'
                    f'<div class="nama"><i></i>{kelas}</div><p class="latin">{latin} ({lain})</p>'
                    f'<ul>{butir}</ul>{recall}</div>')
    st.caption("Ciri di atas adalah panduan umum untuk pemeriksaan manual, bukan aturan yang dipakai model.")

    # --- cara memakai ---
    bagian("Cara memakai", "Tiga langkah dari foto sampai jawaban.")
    langkah = [("Siapkan foto", "Foto satu ikan yang terlihat utuh dan memenuhi gambar, dengan cahaya yang cukup."),
               ("Buka menu Uji foto", "Unggah satu atau beberapa file, atau ambil langsung memakai kamera."),
               ("Baca hasilnya", "Lihat jawaban kedua model. Jika berbeda atau keyakinannya rendah, periksa manual.")]
    for col, (i, (judul, isi)) in zip(st.columns(3, gap="medium"), enumerate(langkah, 1)):
        col.html(f'<div class="langkah"><div class="no">Langkah {i}</div><div class="jdl">{judul}</div><div class="isi">{isi}</div></div>')


def halaman_uji():
    kepala("Uji foto", "Unggah foto satu ikan, atau ambil langsung dengan kamera. "
           "Hasil terbaik didapat jika ikan terlihat utuh dan memenuhi gambar.")
    tersedia = [n for n in NAMA_MODEL if model_tersedia(n)]
    if not tersedia:
        st.error(f"File model belum ada. Taruh file .pth di folder: {MODEL_DIR}")
        return

    with st.sidebar:
        st.subheader("Pengaturan")
        ambang = st.slider("Batas keyakinan", 0.40, 0.95, 0.70, 0.05,
                           help="Jawaban di bawah batas ini ditandai perlu diperiksa.")
        pakai_rollout = st.toggle("Peta perhatian ViT", value=True)

    bagian("1. Pilih foto")
    sumber = st.segmented_control("Sumber foto", ["Unggah file", "Kamera"], default="Unggah file") or "Unggah file"
    files = []
    if sumber == "Kamera":
        foto = st.camera_input("Ambil foto")
        files = [foto] if foto else []
    else:
        files = st.file_uploader("Foto ikan", type=["jpg", "jpeg", "png", "webp", "bmp", "jfif"],
                                 accept_multiple_files=True) or []
    if not files:
        st.info("Belum ada foto. Kamu bisa memilih beberapa file sekaligus.")
        return

    bagian("2. Hasil identifikasi", f"{len(files)} foto diproses.")
    rekap = []
    for i, f in enumerate(files):
        try:
            img = buka_gambar(f)
        except (OSError, MemoryError, Image.DecompressionBombError):
            st.warning(f"{getattr(f, 'name', 'Foto')} tidak bisa dibaca sebagai gambar.")
            continue
        padded, x = preprocess(img)
        nama_file = getattr(f, "name", "foto_kamera.jpg")
        with st.container(border=True):
            kiri, kanan = st.columns([1, 1.5], gap="large")
            kiri.image(img, caption=nama_file, width="stretch")
            jawaban, baris = {}, {"foto": nama_file}
            for col, nama in zip(kanan.columns(len(tersedia)), tersedia):
                prob = prediksi(muat_model(nama), x)
                k = int(prob.argmax())
                jawaban[nama] = (CLASSES[k], float(prob[k]))
                baris[nama], baris[f"keyakinan {nama}"] = CLASSES[k], round(float(prob[k]), 4)
                col.html(f'<div class="putusan" style="--w:{WARNA.get(CLASSES[k], "#888")}"><div class="model">{nama}</div>'
                         f'<div class="nama"><i></i>{CLASSES[k]}</div><div class="nilai">keyakinan {prob[k]:.1%}</div></div>')
                col.plotly_chart(grafik_probabilitas(prob), width="stretch", key=f"p{i}-{nama}",
                                 config={"displayModeBar": False})
            rekap.append(baris)

            nama_jenis = {j for j, _ in jawaban.values()}
            ragu = [n for n, (_, p) in jawaban.items() if p < ambang]
            if len(nama_jenis) > 1:
                kanan.error("Kedua model berbeda jawaban. Periksa ciri ikannya secara manual.")
            elif ragu:
                kanan.warning(f"Keyakinan {' dan '.join(ragu)} di bawah batas. Coba foto yang lebih jelas.")
            elif len(jawaban) > 1:
                kanan.success(f"Kedua model sepakat: {next(iter(nama_jenis))}.")

            with st.expander("Lihat cara model membaca foto ini"):
                gambar = [(img, "Foto asli"), (auto_portrait(img), "Diputar tegak"), (padded, "Masukan model")]
                if pakai_rollout and "ViT-B/16" in tersedia:
                    heat = attention_rollout(muat_model("ViT-B/16"), x)
                    gambar.append((overlay(padded, heat), "Perhatian ViT"))
                for col, (g, judul) in zip(st.columns(len(gambar)), gambar):
                    col.image(g, caption=judul, width="stretch")
                if len(gambar) == 4:
                    st.caption("Attention rollout: merah berarti bagian itu lebih banyak diperhatikan ViT. "
                               "Ini petunjuk, bukan bukti bahwa jawabannya benar.")

    if rekap:
        st.download_button("Unduh rekap hasil (CSV)", pd.DataFrame(rekap).to_csv(index=False), "rekap_uji.csv", "text/csv")
        st.caption("Model hanya mengenal tiga jenis ikan. Foto lain tetap akan dimasukkan ke salah satunya. "
                   "Keyakinan tinggi tidak selalu berarti benar.")


def halaman_performa():
    kepala("Performa model", "Hasil pada data test, yaitu foto yang tidak dipakai untuk melatih model.")
    data = hasil_test()
    if not data:
        st.info("Salin prediksi_test_vit.csv dan prediksi_test_resnet50.csv ke folder hasil.")
        return

    bagian("Perbandingan kedua model")
    kolom = st.columns(len(data) * 2)
    for i, (nama, d) in enumerate(data.items()):
        _, tabel = metrik_kelas(d)
        akurasi = (d["class_name"] == d["prediksi"]).mean()
        kolom[i * 2].metric(f"Akurasi {nama}", f"{akurasi:.1%}", border=True)
        kolom[i * 2 + 1].metric(f"F1 rata-rata {nama}", f"{tabel['F1'].mean():.1%}", border=True)

    banding = pd.concat([metrik_kelas(d)[1].assign(Model=n, Jenis=CLASSES) for n, d in data.items()])
    bagian("Recall per jenis", "Dari semua foto suatu jenis, berapa persen yang berhasil dikenali.")
    fig = px.bar(banding, x="Jenis", y="Recall", color="Model", barmode="group", text_auto=".0%",
                 color_discrete_map=WARNA_MODEL, range_y=[0, 1.05])
    st.plotly_chart(rapikan(fig).update_layout(yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None), width="stretch")

    bagian("Rincian per model")
    nama = st.segmented_control("Rincian untuk model", list(data), default=list(data)[0]) or list(data)[0]
    d = data[nama]
    cm, tabel = metrik_kelas(d)
    kiri, kanan = st.columns(2, gap="large")
    kiri.markdown("**Confusion matrix**")
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", labels=dict(x="Jawaban model", y="Jenis asli"))
    kiri.plotly_chart(rapikan(fig, 340).update_layout(coloraxis_showscale=False), width="stretch")
    kanan.markdown("**Metrik per jenis**")
    kanan.dataframe(tabel.style.format({"Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.1%}"}), width="stretch")

    salah = d[d["class_name"] != d["prediksi"]]
    if len(salah):
        hitung = salah.groupby(["class_name", "prediksi"]).size().sort_values(ascending=False)
        (asli, tebak), n = hitung.index[0], int(hitung.iloc[0])
        kanan.info(f"Kesalahan paling sering: {asli} dijawab {tebak} ({n} dari {len(salah)} kesalahan).")
    bagian(f"Foto yang salah dijawab ({len(salah)})")
    if len(salah):
        st.dataframe(salah.rename(columns={"class_name": "asli"})[["nama", "sumber", "asli", "prediksi", "keyakinan"]],
                     hide_index=True, width="stretch",
                     column_config={"keyakinan": st.column_config.ProgressColumn("keyakinan", min_value=0, max_value=1, format="percent")})
    else:
        st.success("Tidak ada foto test yang salah dijawab oleh model ini.")


def halaman_training():
    kepala("Riwayat training", "Perkembangan akurasi dan loss di setiap epoch. "
           "Model yang dipakai diambil dari epoch dengan loss validation terendah.")
    data = {n: baca_csv(f"riwayat_training_{k}.csv") for n, (_, k) in NAMA_MODEL.items()}
    data = {n: h for n, h in data.items() if h is not None}
    if not data:
        st.info("Salin riwayat_training_vit.csv dan riwayat_training_resnet50.csv ke folder hasil.")
        return
    for tab, (nama, h) in zip(st.tabs(list(data)), data.items()):
        with tab:
            terbaik = h.loc[h["val_loss"].idxmin()]
            bagian("Model terpilih", f"Epoch dengan loss validation terendah untuk {nama}.")
            a, b, c = st.columns(3)
            a.metric("Epoch terpilih", f"{int(terbaik['epoch'])} dari {len(h)}", border=True)
            b.metric("Akurasi train", f"{terbaik['train_accuracy']:.1%}", border=True)
            c.metric("Akurasi validation", f"{terbaik['val_accuracy']:.1%}", border=True)
            bagian("Kurva belajar", "Garis abu-abu menandai epoch yang dipilih.")
            for col, kunci, judul in zip(st.columns(2), ["accuracy", "loss"], ["Akurasi", "Loss"]):
                fig = go.Figure()
                for bagian_data, label, gaya in [("train", "Train", "dot"), ("val", "Validation", "solid")]:
                    fig.add_scatter(x=h["epoch"], y=h[f"{bagian_data}_{kunci}"], name=label,
                                    line=dict(color=WARNA_MODEL[nama], dash=gaya, width=2.5))
                fig.add_vline(x=terbaik["epoch"], line_width=1, line_color="gray")
                col.plotly_chart(rapikan(fig).update_layout(title=judul), width="stretch", key=f"{nama}-{kunci}")

            bagian("Hasil tiap epoch", "Baris berwarna adalah epoch yang dipilih sebagai model akhir.")
            fmt = {c: "{:.1%}" for c in h.columns if c.endswith("accuracy")}
            fmt.update({c: "{:.4f}" for c in h.columns if c.endswith("loss")})
            tandai = lambda r: ["background-color: rgba(27,154,170,.28); font-weight: 600" if r["epoch"] == terbaik["epoch"] else ""
                                for _ in r]
            st.dataframe(h.style.format(fmt).apply(tandai, axis=1), hide_index=True, width="stretch",
                         height=min(40 + 35 * len(h), 520))
            st.download_button("Unduh tabel epoch (CSV)", h.to_csv(index=False), f"riwayat_training_{NAMA_MODEL[nama][1]}.csv",
                               "text/csv", key=f"unduh-{nama}")


def halaman_metode():
    kepala("Cara kerjanya", "Dari foto sampai jawaban.")
    bagian("Alur pengolahan foto")
    langkah = [("Koreksi orientasi", "Penanda rotasi dari kamera dibaca, lalu foto diubah ke RGB."),
               ("Diputar tegak", "Foto mendatar diputar 90 derajat agar arah ikan konsisten."),
               ("Diubah ke ukuran model", "Rasio dijaga dan sisanya diisi warna polos, supaya ikan tidak gepeng."),
               ("Klasifikasi", "Model menghasilkan persentase untuk ketiga jenis.")]
    for col, (i, (judul, isi)) in zip(st.columns(4, gap="small"), enumerate(langkah, 1)):
        col.html(f'<div class="langkah"><div class="no">Langkah {i}</div><div class="jdl">{judul}</div><div class="isi">{isi}</div></div>')

    bagian("Dua model yang dibandingkan")
    kiri, kanan = st.columns(2, gap="medium")
    kiri.html(f'<div class="kartu-model" style="--w:{WARNA_MODEL["ViT-B/16"]}"><h3><i></i>ViT-B/16</h3>'
              '<p>Gambar dipotong menjadi patch 16×16 piksel. Tiap patch diberi informasi posisi, lalu '
              'self-attention menghubungkan semua patch, termasuk yang berjauhan.</p></div>')
    kanan.html(f'<div class="kartu-model" style="--w:{WARNA_MODEL["ResNet50"]}"><h3><i></i>ResNet50</h3>'
               '<p>Jaringan konvolusi 50 lapis yang membaca pola lokal seperti tepi dan corak, '
               'lalu menggabungkannya secara bertahap.</p></div>')

    path = HASIL / "konfigurasi.json"
    if path.exists():
        k = json.loads(path.read_text(encoding="utf-8"))
        bagian("Pembagian data")
        for col, (label, kunci) in zip(st.columns(4), [("Total foto", "total_gambar"), ("Train", "train"),
                                                        ("Validation", "val"), ("Test", "test")]):
            col.metric(label, k.get(kunci, "-"), border=True)


st.set_page_config(page_title="Identifikasi Ikan", layout="wide")
st.html(CSS)

with st.sidebar:
    titik = "".join(f'<div><span class="titik" style="background:{WARNA.get(c, "#888")}"></span>{c}</div>' for c in CLASSES)
    st.html(f'<div class="info-side"><div class="judul">Kelas</div>{titik}</div>')

st.navigation([
    st.Page(halaman_beranda, title="Beranda", icon=":material/home:", default=True),
    st.Page(halaman_uji, title="Uji foto", icon=":material/photo_camera:", url_path="uji"),
    st.Page(halaman_performa, title="Performa", icon=":material/bar_chart:", url_path="performa"),
    st.Page(halaman_training, title="Training", icon=":material/show_chart:", url_path="training"),
    st.Page(halaman_metode, title="Cara kerja", icon=":material/info:", url_path="metode"),
], position="sidebar").run()
