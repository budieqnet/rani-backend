# 🏛️ RANI — Responsive Assistant N Intelligent

## ✨ Apa Itu RANI?

**RANI** adalah sistem **RAG (Retrieval-Augmented Generation)** khusus untuk Pengadilan Agama Medan. Ia:

- 📚 **Mengindeks 36 dokumen hukum** — UU, PERMA, SEMA, PP, KHI, dan peraturan lain
- 🔍 **Mencari pasal yang relevan** — Hybrid search: BM25 (keyword) + Vector similarity (semantic)
- 🤖 **Menjawab dengan sitasi** — Setiap jawaban disertai referensi pasal & dokumen sumber
- 🏠 **Berjalan 100% lokal** — Embedding via Ollama (`bge-m3`), Generation via Ollama/NVIDIA
- 💾 **Caching cerdas** — Jawaban tercache, embedding incremental, hash-based change detection

---

## 🎯 Fitur Utama

| Fitur | Deskripsi |
|-------|-----------|
| **Hybrid Retrieval** | BM25 + Dense vector (bge-m3, 1024-d) dengan reciprocal rank fusion |
| **Pasal-aware Chunking** | Parsing otomatis struktur "Pasal X Ayat Y" dari PDF hukum |
| **Multi-provider Generation** | Ollama (default) atau NVIDIA Nemotron via env var |
| **API Key Rotation** | Round-robin multiple API keys untuk rate-limit resilience |
| **Chat History** | SQLite + session UUID, context-aware follow-up |
| **Streaming Ready** | Arsitektur siap Server-Sent Events / WebSocket |
| **Monitoring** | `rani-monitor.py` untuk inspeksi cache & embedding |

---

## 📦 Struktur Proyek

```
rani/
├── rani-api.py          # 🚀 Flask API server (port 5000 default)
├── rani-embed.py        # 📥 Embedding pipeline (offline, batch)
├── rani-monitor.py      # 📊 CLI monitoring & inspeksi
├── config.json          # ⚙️ Daftar sumber dokumen & cache config
├── requirements.txt     # 📋 Python dependencies
├── .env                 # 🔐 API keys & provider config (jangan commit!)
├── sumber/              # 📂 36 file PDF/TXT hukum Indonesia
├── embeddings_rani.npy  # 🧠 Vector database (numpy memmap)
├── embed_cache.json     # 💾 Cached embeddings per chunk
├── cache_jawaban.db     # 🗃️ SQLite: chat history + answer cache
└── file_hashes.json     # 🔍 SHA256 untuk deteksi perubahan file
```

---

## 🚀 Quick Start

### 1. Prasyarat

- **Python 3.10+**
- **Ollama** terinstall & running (`ollama serve`)
- Model embedding: `ollama pull bge-m3`
- Model generasi (contoh): `ollama pull gemma4:31b`

### 2. Install Dependencies

```bash
git clone https://github.com/budieqnet/rani-backend.git
cd rani-backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Konfigurasi Environment

Salin `.env.example` → `.env` dan isi:

```bash
# Provider generasi: "ollama" (default) atau "nvidia"
GEN_PROVIDER=ollama

# Ollama
OLLAMA_BASE_URL=https://ollama.com          # untuk generation (cloud)
OLLAMA_EMBED_BASE_URL=http://localhost:11434 # untuk embedding (local)
OLLAMA_GEN_MODEL=gemma4:31b
OLLAMA_EMBED_MODEL=bge-m3

# API Keys (bisa multiple, dipakai round-robin)
OLLAMA_API_KEY_1=sk-xxx
OLLAMA_API_KEY_2=sk-yyy
# ... sampai _5

# Atau NVIDIA (jika GEN_PROVIDER=nvidia)
# NVIDIA_API_KEY_1=...
```

### 4. Bangun Index Embedding (sekali / saat dokumen berubah)

```bash
python rani-embed.py          # incremental (hanya file baru/berubah)
python rani-embed.py --force  # full rebuild
python rani-embed.py --status # cek status file
```

### 5. Jalankan API Server

```bash
python rani-api.py
# → Running on http://0.0.0.0:5000
```

---

## 📡 API Endpoints

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `POST` | `/api/chat` | Kirim pertanyaan, dapatkan jawab + sitasi |
| `GET` | `/api/history/<session_id>` | Riwayat chat session |
| `DELETE` | `/api/history/<session_id>` | Hapus session |
| `GET` | `/api/health` | Health check |

### Contoh Request

```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Apa syarat dispensasi nikah di bawah umur?",
    "session_id": "optional-uuid"
  }'
```

### Contoh Response

```json
{
  "answer": "Berdasarkan UU No. 1 Tahun 1974 jo. PERMA No. 5 Tahun 2019...",
  "citations": [
    {"doc": "uu-1-1974-perkawinan-a.pdf", "pasal": "Pasal 7", "ayat": "1"},
    {"doc": "perma-5-2019-dispensasi-nikah.pdf", "pasal": "Pasal 4", "ayat": "2"}
  ],
  "session_id": "abc-123",
  "cached": false
}
```

---

## 📚 Daftar Dokumen Terindeks (36)

| Kategori | Dokumen |
|----------|---------|
| **UU Perkawinan** | UU 1/1974, UU 16/2019, PP 9/1975, PP 10/1983, PP 45/1990 |
| **KHI** | Khi-id.pdf (Kompilasi Hukum Islam) |
| **PERMA** | 1/2014, 1/2016, 1/2019, 2/2015, 2/2025, 3/2017, 3/2022, 4/2019, 4/2025, 5/2019, 7/2022, 14/2016 |
| **SEMA** | 1/2022, 1/2025, 2/2024, 3/2023 |
| **UU Lain** | UU 3/2006, UU 7/1989, UU 18/2003, UU 19/2008, UU 21/2008, UU 23/2011, UU 27/2022, UU 3/2026, UU 41/2004, UU 48/2009, UU 50/2009 |

> Kelola daftar di `config.json` → `"DAFTAR_SUMBER"`

---

## 🛠️ Perintah Berguna

```bash
# Embedding
python rani-embed.py --status      # Lihat status tiap file
python rani-embed.py --force       # Rebuild total

# Monitoring
python rani-monitor.py             # Inspeksi cache & stats

# Development
python -m flask --app rani-api run --debug  # Auto-reload
```

---

## 🏗️ Arsitektur Singkat

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   User      │────▶│  rani-api.py │────▶│  Hybrid Search  │
│   Question  │     │  (Flask)     │     │  BM25 + Vector  │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
                    ┌──────────────┐               ▼
                    │  LLM Gen     │◀────┌─────────────────┐
                    │  (Ollama/    │     │  Top-K Chunks   │
                    │   NVIDIA)    │     │  + Pasal Context│
                    └──────────────┘     └─────────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │  Answer +    │
                    │  Citations   │
                    └──────────────┘
```

**Embedding Pipeline** (`rani-embed.py`):
```
PDF/TXT → Parse Pasal → Chunk (max 512 tok) → Embed (bge-m3) → NPY + JSON Cache
```

---

## ⚙️ Konfigurasi Lanjutan

| Variabel | Default | Deskripsi |
|----------|---------|-----------|
| `GEN_PROVIDER` | `ollama` | `ollama` \| `nvidia` |
| `OLLAMA_MAX_TOKENS` | `16384` | Max token generation |
| `OLLAMA_GEN_TIMEOUT` | `180` | Timeout detik |
| `BM25_WEIGHT` | `0.5` | Bobot BM25 vs Vector (0-1) |
| `TOP_K` | `8` | Jumlah chunk diambil |
| `CACHE_TTL_DAYS` | `30` | Umur cache jawaban |

---

## 🤝 Kontribusi

1. Fork repo ini
2. Buat branch: `git checkout -b fitur-baru`
3. Commit: `git commit -m "feat: tambah fitur X"`
4. Push: `git push origin fitur-baru`
5. Buat **Pull Request**

> **Catatan:** File PDF di `sumber/` bersifat referensi hukum publik. Jika menambah dokumen, pastikan sumbernya sah & tambahkan ke `config.json`.

---

## 📄 Lisensi

**MIT License** — bebas digunakan, dimodifikasi, dan didistribusikan.

---

## 🙏 Acknowledgments

- **Ollama** — Local LLM runtime
- **BGE-M3** (BAAI) — Multilingual embedding model
- **PyMuPDF (fitz)** — PDF parsing
- **rank-bm25** — BM25 implementation
- Semua peraturan perundang-undangan Indonesia yang dijadikan referensi

---

## 💬 Butuh Bantuan?

- **Issues**: [GitHub Issues](https://github.com/budieqnet/rani-backend/issues)
- **Discussion**: [GitHub Discussions](https://github.com/budieqnet/rani-backend/discussions)

---

> **Disclaimer**: RANI adalah alat bantu riset hukum, **bukan pengganti nasihat hukum profesional**. Selalu konsultasi dengan advokat/penasehat hukum untuk keputusan hukum yang mengikat.

---

⭐ **Star repo ini kalau bermanfaat!** ⭐
