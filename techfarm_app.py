"""
╔════════════════════════════════════════════════╗
║       TECHFARM - AI CROP DISEASE DETECTOR      ║
║       Team Walter White | Janagan & Rithan     ║
╚════════════════════════════════════════════════╝

Requirements:
    pip install anthropic flask pillow

Usage:
    python techfarm_app.py

Then open http://localhost:5000 in your browser.
"""

import os
import base64
import anthropic
from flask import Flask, request, jsonify, render_template_string
from PIL import Image
import io

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "YOUR_API_KEY_HERE")
client = anthropic.Anthropic(api_key=API_KEY)

app = Flask(__name__)

# ─────────────────────────────────────────────
# CORE AI FUNCTION
# ─────────────────────────────────────────────
def analyze_crop_image(image_bytes: bytes, crop_name: str = "unknown") -> dict:
    """
    Send crop image to Claude Vision and get disease diagnosis + solutions.
    Returns a dict with: disease, severity, symptoms, causes, solutions, prevention
    """

    # Encode image to base64
    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    # Detect media type from bytes
    if image_bytes[:3] == b'\xff\xd8\xff':
        media_type = "image/jpeg"
    elif image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        media_type = "image/png"
    elif image_bytes[:4] == b'RIFF':
        media_type = "image/webp"
    else:
        media_type = "image/jpeg"  # Default fallback

    prompt = f"""You are TechFarm AI, an expert agricultural plant pathologist and agronomist.

A farmer has uploaded a crop image for diagnosis. The crop type is: {crop_name if crop_name != "unknown" else "please identify from image"}.

Analyze the image carefully and respond ONLY in the following JSON format (no extra text, no markdown):

{{
  "crop_identified": "name of crop detected",
  "disease_detected": "name of disease or 'Healthy Crop'",
  "severity": "Low / Medium / High / Critical",
  "confidence": "percentage like 85%",
  "symptoms_observed": ["symptom 1", "symptom 2", "symptom 3"],
  "root_causes": ["cause 1", "cause 2"],
  "immediate_solutions": [
    {{"step": 1, "action": "what to do", "product": "product name if any", "dosage": "how much"}},
    {{"step": 2, "action": "what to do", "product": "product name if any", "dosage": "how much"}}
  ],
  "organic_alternatives": ["organic solution 1", "organic solution 2"],
  "prevention_tips": ["tip 1", "tip 2", "tip 3"],
  "estimated_yield_loss": "percentage if untreated",
  "recovery_time": "days/weeks expected",
  "alert_level": "GREEN / YELLOW / ORANGE / RED"
}}

Be specific, practical, and farmer-friendly in your advice."""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1500,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ],
            }
        ],
    )

    import json
    raw = response.content[0].text.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    result = json.loads(raw.strip())
    return result


# ─────────────────────────────────────────────
# HTML FRONTEND (embedded)
# ─────────────────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TechFarm AI – Crop Disease Detector</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
  :root {
    --green: #2d6a2d;
    --lime: #8bc34a;
    --soil: #5c3317;
    --cream: #f5f0e8;
    --dark: #0f1a0f;
    --red: #c0392b;
    --orange: #e67e22;
    --yellow: #f1c40f;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    background: var(--dark);
    color: var(--cream);
    font-family: 'Space Mono', monospace;
    min-height: 100vh;
  }
  header {
    background: linear-gradient(135deg, #0f1a0f 0%, #1a3a1a 60%, #2d6a2d 100%);
    padding: 24px 40px;
    border-bottom: 3px solid var(--lime);
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .logo { font-family: 'Syne', sans-serif; font-size: 2rem; font-weight: 800; color: var(--lime); letter-spacing: -1px; }
  .tagline { font-size: 0.75rem; color: #7aaa5a; margin-top: 4px; }
  .badge { background: var(--lime); color: var(--dark); padding: 4px 12px; border-radius: 20px; font-size: 0.7rem; font-weight: 700; margin-left: auto; }

  main { max-width: 960px; margin: 40px auto; padding: 0 20px; }

  .upload-zone {
    border: 2px dashed var(--lime);
    border-radius: 16px;
    padding: 60px 40px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s;
    background: rgba(45,106,45,0.08);
    position: relative;
  }
  .upload-zone:hover, .upload-zone.drag-over {
    background: rgba(139,195,74,0.15);
    border-color: #a5d96a;
  }
  .upload-icon { font-size: 3rem; margin-bottom: 16px; }
  .upload-zone h2 { font-family: 'Syne', sans-serif; font-size: 1.4rem; margin-bottom: 8px; }
  .upload-zone p { color: #7aaa5a; font-size: 0.8rem; }
  #fileInput { display: none; }

  .crop-selector { margin: 24px 0; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  .crop-selector label { font-size: 0.8rem; color: var(--lime); }
  .crop-selector select {
    background: #1a3a1a;
    color: var(--cream);
    border: 1px solid var(--lime);
    padding: 8px 16px;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    cursor: pointer;
  }

  .analyze-btn {
    width: 100%;
    padding: 18px;
    background: linear-gradient(135deg, var(--lime), #5a9a2a);
    color: var(--dark);
    border: none;
    border-radius: 12px;
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 800;
    cursor: pointer;
    letter-spacing: 1px;
    transition: all 0.3s;
    margin-top: 16px;
  }
  .analyze-btn:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(139,195,74,0.4); }
  .analyze-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

  #preview { max-width: 100%; max-height: 300px; border-radius: 12px; margin: 20px auto; display: none; border: 2px solid var(--lime); }

  .loader {
    display: none;
    text-align: center;
    padding: 40px;
  }
  .loader .spinner {
    width: 48px; height: 48px;
    border: 4px solid #1a3a1a;
    border-top-color: var(--lime);
    border-radius: 50%;
    animation: spin 1s linear infinite;
    margin: 0 auto 16px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  #result { display: none; margin-top: 32px; }

  .alert-banner {
    padding: 16px 24px;
    border-radius: 12px;
    font-family: 'Syne', sans-serif;
    font-size: 1.2rem;
    font-weight: 800;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .alert-GREEN { background: rgba(45,106,45,0.5); border: 2px solid var(--lime); }
  .alert-YELLOW { background: rgba(241,196,15,0.2); border: 2px solid var(--yellow); }
  .alert-ORANGE { background: rgba(230,126,34,0.2); border: 2px solid var(--orange); }
  .alert-RED { background: rgba(192,57,43,0.2); border: 2px solid var(--red); }

  .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media(max-width:640px){ .cards { grid-template-columns: 1fr; } }

  .card {
    background: #111f11;
    border: 1px solid #2a4a2a;
    border-radius: 12px;
    padding: 20px;
  }
  .card h3 {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    color: var(--lime);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .card ul { list-style: none; }
  .card ul li { padding: 6px 0; border-bottom: 1px solid #1a3a1a; font-size: 0.82rem; line-height: 1.5; }
  .card ul li:last-child { border-bottom: none; }
  .card ul li::before { content: "▶ "; color: var(--lime); font-size: 0.7rem; }

  .solution-step {
    background: #0f1f0f;
    border-left: 3px solid var(--lime);
    padding: 12px 16px;
    margin: 8px 0;
    border-radius: 0 8px 8px 0;
    font-size: 0.82rem;
  }
  .solution-step .step-num {
    background: var(--lime);
    color: var(--dark);
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    margin-right: 8px;
  }
  .solution-step .product { color: var(--lime); font-weight: 700; margin-top: 6px; }
  .solution-step .dosage { color: #aaa; font-size: 0.78rem; }

  .stat-row { display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }
  .stat {
    background: #1a3a1a;
    padding: 12px 20px;
    border-radius: 10px;
    text-align: center;
    flex: 1;
    min-width: 120px;
  }
  .stat .val { font-family: 'Syne', sans-serif; font-size: 1.3rem; font-weight: 800; color: var(--lime); }
  .stat .lbl { font-size: 0.7rem; color: #7aaa5a; margin-top: 4px; }

  .confidence-bar { height: 8px; background: #1a3a1a; border-radius: 4px; margin-top: 8px; overflow: hidden; }
  .confidence-fill { height: 100%; background: linear-gradient(90deg, var(--lime), #a5d96a); border-radius: 4px; transition: width 1s ease; }

  footer {
    text-align: center;
    padding: 32px;
    color: #3a6a3a;
    font-size: 0.75rem;
    margin-top: 60px;
    border-top: 1px solid #1a3a1a;
  }
</style>
</head>
<body>

<header>
  <div>
    <div class="logo">🌿 TECHFARM AI</div>
    <div class="tagline">AI Drone Crop Monitoring — Team Walter White</div>
  </div>
  <div class="badge">DISEASE DETECTOR v1.0</div>
</header>

<main>
  <div class="upload-zone" id="uploadZone" onclick="document.getElementById('fileInput').click()">
    <div class="upload-icon">📸</div>
    <h2>Upload Crop Image</h2>
    <p>Drag & drop or click to select · JPG, PNG, WEBP supported</p>
    <input type="file" id="fileInput" accept="image/*">
  </div>

  <img id="preview" alt="Crop preview">

  <div class="crop-selector">
    <label>CROP TYPE:</label>
    <select id="cropType">
      <option value="unknown">Auto-Detect from Image</option>
      <option value="banana">Banana</option>
      <option value="rice">Rice / Paddy</option>
      <option value="tomato">Tomato</option>
      <option value="cotton">Cotton</option>
      <option value="sugarcane">Sugarcane</option>
      <option value="maize">Maize / Corn</option>
      <option value="wheat">Wheat</option>
      <option value="groundnut">Groundnut</option>
      <option value="onion">Onion</option>
      <option value="chilli">Chilli</option>
    </select>
  </div>

  <button class="analyze-btn" id="analyzeBtn" onclick="analyzeImage()" disabled>
    🔬 ANALYZE CROP DISEASE
  </button>

  <div class="loader" id="loader">
    <div class="spinner"></div>
    <p>TechFarm AI is analyzing your crop...</p>
    <p style="color:#7aaa5a; font-size:0.75rem; margin-top:8px;">Scanning for diseases, pests & deficiencies</p>
  </div>

  <div id="result"></div>
</main>

<footer>
  TECHFARM AI · Team Walter White · Presented by Janagan R S & Rithan S<br>
  "Empowering farmers with technology for a greener future"
</footer>

<script>
  let selectedFile = null;

  const uploadZone = document.getElementById('uploadZone');
  const fileInput = document.getElementById('fileInput');

  uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
  uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) loadFile(file);
  });

  fileInput.addEventListener('change', e => {
    if (e.target.files[0]) loadFile(e.target.files[0]);
  });

  function loadFile(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = e => {
      const preview = document.getElementById('preview');
      preview.src = e.target.result;
      preview.style.display = 'block';
    };
    reader.readAsDataURL(file);
    document.getElementById('analyzeBtn').disabled = false;
    document.getElementById('result').style.display = 'none';
  }

  async function analyzeImage() {
    if (!selectedFile) return;

    document.getElementById('loader').style.display = 'block';
    document.getElementById('result').style.display = 'none';
    document.getElementById('analyzeBtn').disabled = true;

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('crop_name', document.getElementById('cropType').value);

    try {
      const res = await fetch('/analyze', { method: 'POST', body: formData });
      const data = await res.json();
      document.getElementById('loader').style.display = 'none';
      if (data.error) { alert('Error: ' + data.error); }
      else renderResult(data);
    } catch(e) {
      document.getElementById('loader').style.display = 'none';
      alert('Connection error. Check server.');
    }
    document.getElementById('analyzeBtn').disabled = false;
  }

  function alertIcon(level) {
    return { GREEN: '✅', YELLOW: '⚠️', ORANGE: '🔶', RED: '🚨' }[level] || '🔬';
  }

  function renderResult(d) {
    const confNum = parseInt(d.confidence) || 80;
    const result = document.getElementById('result');
    result.style.display = 'block';

    result.innerHTML = `
      <div class="alert-banner alert-${d.alert_level}">
        ${alertIcon(d.alert_level)}
        ${d.disease_detected} — ${d.alert_level} ALERT
      </div>

      <div class="stat-row">
        <div class="stat">
          <div class="val">${d.confidence}</div>
          <div class="lbl">Confidence</div>
          <div class="confidence-bar"><div class="confidence-fill" style="width:${confNum}%"></div></div>
        </div>
        <div class="stat">
          <div class="val">${d.severity}</div>
          <div class="lbl">Severity</div>
        </div>
        <div class="stat">
          <div class="val">${d.estimated_yield_loss}</div>
          <div class="lbl">Yield Loss (if untreated)</div>
        </div>
        <div class="stat">
          <div class="val">${d.recovery_time}</div>
          <div class="lbl">Recovery Time</div>
        </div>
      </div>

      <div style="margin-bottom:16px;">
        <div class="card" style="margin-bottom:0;">
          <h3>💊 Immediate Treatment Steps</h3>
          ${(d.immediate_solutions||[]).map(s => `
            <div class="solution-step">
              <span class="step-num">STEP ${s.step}</span>${s.action}
              ${s.product ? `<div class="product">🧪 ${s.product}</div>` : ''}
              ${s.dosage ? `<div class="dosage">Dosage: ${s.dosage}</div>` : ''}
            </div>
          `).join('')}
        </div>
      </div>

      <div class="cards">
        <div class="card">
          <h3>🔍 Symptoms Observed</h3>
          <ul>${(d.symptoms_observed||[]).map(s=>`<li>${s}</li>`).join('')}</ul>
        </div>
        <div class="card">
          <h3>🌿 Root Causes</h3>
          <ul>${(d.root_causes||[]).map(s=>`<li>${s}</li>`).join('')}</ul>
        </div>
        <div class="card">
          <h3>🍃 Organic Alternatives</h3>
          <ul>${(d.organic_alternatives||[]).map(s=>`<li>${s}</li>`).join('')}</ul>
        </div>
        <div class="card">
          <h3>🛡️ Prevention Tips</h3>
          <ul>${(d.prevention_tips||[]).map(s=>`<li>${s}</li>`).join('')}</ul>
        </div>
      </div>
    `;
  }
</script>
</body>
</html>"""


# ─────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    crop_name = request.form.get("crop_name", "unknown")

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read and optionally resize large images
        image_bytes = file.read()
        img = Image.open(io.BytesIO(image_bytes))

        # Resize if too large (max 1024px on longest side)
        max_size = 1024
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            image_bytes = buf.getvalue()

        result = analyze_crop_image(image_bytes, crop_name)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────
# OPTIONAL: CLI MODE
# ─────────────────────────────────────────────
def cli_analyze(image_path: str, crop_name: str = "unknown"):
    """Run analysis from command line."""
    print(f"\n🌿 TechFarm AI — Analyzing: {image_path}\n")
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    result = analyze_crop_image(image_bytes, crop_name)
    import json
    print(json.dumps(result, indent=2))


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] != "web":
        # CLI mode: python techfarm_app.py image.jpg banana
        crop = sys.argv[2] if len(sys.argv) >= 3 else "unknown"
        cli_analyze(sys.argv[1], crop)
    else:
        # Web mode (default)
        print("\n" + "="*50)
        print("  🌿 TECHFARM AI — Crop Disease Detector")
        print("  Team Walter White | Janagan R S, Rithan S")
        print("="*50)
        print("  Open: http://localhost:5000")
        print("="*50 + "\n")
        app.run(debug=True, port=5000)
