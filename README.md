# Clearout Snap

A minimalist, phone-only Progressive Web App (PWA) built for everyday Australians clearing out wardrobes and household items. Snap a photo, crop it cleanly to **4:5 portrait (`1080×1350` JPEG)** on-device, generate ready-to-paste **Vinted Australia** and **Facebook Marketplace** listings via Vision AI, save the cropped photo straight to your iPhone Camera Roll via the iOS Web Share API, and copy listings in one tap.

---

## One-Click Mobile Link (Render Free Tier)

Get a permanent `https://` link you can open on your iPhone and add to your Home Screen:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/gamesrm-cloud/clearout-snap)

1. Tap **Deploy to Render** and sign in for free with GitHub.
2. Paste your `OPENROUTER_API_KEY` when prompted (the free `nvidia/nemotron-3.5-super-vl:free` vision model is pre-selected).
3. Once live, open your `https://...onrender.com` URL in **Safari on iPhone** and tap **Share → Add to Home Screen**.

---

## Key Features

- **Guided Multi-Photo & Tag Prompts:** Switch between **Clothing & Shoes** (`Front`, `Brand & Size Tag`, `Back`, `Fabric / Care Tag`, plus extras up to 6 photos) and **Household & Other** (`Main`, `Brand / Base Label`, `Second Angle`, `Close-up`) so AI reads your exact brand, AU size, and fabric labels automatically.
- **Phone-First 4:5 Cropper (Up to 4× Tag Zoom):** Touch drag, two-finger pinch-to-zoom, 1×–4× slider zoom for tight clothing tags, and 90° rotation with strict border clamping (`1080×1350` JPEG).
- **Vinted Australia & FB Marketplace AI Copy:** Generates realistic AUD pricing, Vinted condition/material/parcel tiers (with Australia Post shipping sizing), and local Facebook Marketplace pick-up copy (`Cash or PayID on pick-up`) across all item photos together.
- **One-Tap iPhone Camera Roll Save (All Photos):** Uses the iOS Web Share API (`navigator.share({ files })`) so tapping **Save All Photos to Camera Roll** saves your full `4:5` photo set straight into Photos.
- **One-Tap Copy & Instant Editing:** Copy full listing text, just the title, or just the description in one tap. Tweaks to price, title, or description save automatically.
- **Zero Server Storage + Local IndexedDB Persistence:** The FastAPI backend is completely stateless—no database and no uploaded photos written to disk. All cropped 4:5 JPEG `Blob`s and listings stay safely in your browser's **IndexedDB** even if you close Safari.

---

## Folder Structure

```text
clearout-snap/
├── .env.example
├── .gitignore
├── README.md
├── main.py                  # FastAPI server: serves PWA + /api/analyze endpoint
├── render.yaml              # 1-click Render Blueprint (Singapore free tier)
├── requirements.txt
└── static/
    ├── index.html           # Complete mobile-first PWA UI + Canvas cropper + IndexedDB
    └── manifest.json        # PWA manifest (standalone display, matte black theme)
```

---

## Quickstart

1. **Create a virtual environment and install dependencies** (Python 3.10+):
   ```bash
   cd clearout-snap
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure a Vision API key (OpenRouter or DeepSeek):**
   ```bash
   cp .env.example .env
   ```
   - **Option A — OpenRouter (`OPENROUTER_API_KEY`):** Recommended low-cost and free vision models include `google/gemma-4-31b-it:free` (\$0 free tier), `qwen/qwen3.7-flash`, `deepseek/deepseek-v4.1-flash`, or `openai/gpt-4o-mini`.
   - **Option B — Direct DeepSeek (`DEEPSEEK_API_KEY`):** Uses `https://api.deepseek.com/chat/completions` with `DEEPSEEK_MODEL=deepseek-flash` (DeepSeek V4.1 Flash natively supports image inputs; `deepseek-v4-pro` is text-only).

3. **Run the server:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000` (or test the UI right away using the built-in **Try Sample Item Photo** preview mode even before adding a key).

---

## Testing on Your iPhone (Real Camera + Camera Roll)

Because iOS Safari requires **HTTPS** for full PWA Home Screen installation, Clipboard API, and Web Share API image saving on non-localhost URLs, run the app locally and expose a temporary HTTPS tunnel:

```bash
# Terminal 1: start Clearout Snap locally
uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2: create an instant free HTTPS URL for your phone
cloudflared tunnel --url http://localhost:8000
# (or: npx localtunnel --port 8000)
```

1. Open the generated `https://...` URL in **Safari** on your iPhone.
2. Tap Safari's **Share** button &rarr; **Add to Home Screen** to install **Clearout Snap** as a standalone app.
3. Enter your pickup suburb once (e.g., `Marrickville NSW`), snap an item with your rear camera, crop to `4:5`, tap **Generate Vinted & FB Listings**, then:
   - Tap **Save 4:5 Photo to Camera Roll** &rarr; **Save Image** in the iOS share sheet.
   - Tap **Copy Title** / **Copy Description** / **Copy Full Listing** and paste straight into Vinted Australia or Facebook Marketplace.
