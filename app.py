

import os
import io
import json
import base64
import logging
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS


from load_final import preprocess_slice_test   

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)   


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH  = os.getenv('MODEL_PATH', os.path.join(BASE_DIR, 'unet_final.pth'))
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_IMG_PX  = 512           

log.info(f"Device : {DEVICE}")
log.info(f"Model  : {MODEL_PATH}")




class encoder_block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        s = self.conv(x)
        return s, self.pool(s)


class decoder_block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.up   = nn.ConvTranspose2d(i, o, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(o * 2, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:])
        return self.conv(torch.cat([x, skip], dim=1))


class Unet_model(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.e1 = encoder_block(1,   64)
        self.e2 = encoder_block(64,  128)
        self.e3 = encoder_block(128, 256)
        self.e4 = encoder_block(256, 512)
        self.b  = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.d1 = decoder_block(1024, 512)
        self.d2 = decoder_block(512,  256)
        self.d3 = decoder_block(256,  128)
        self.d4 = decoder_block(128,   64)
        self.out = nn.Conv2d(64, 4, 1)

    def forward(self, x):
        s1, p1 = self.e1(x)
        s2, p2 = self.e2(p1)
        s3, p3 = self.e3(p2)
        s4, p4 = self.e4(p3)
        b      = self.b(p4)
        d1     = self.d1(b,  s4)
        d2     = self.d2(d1, s3)
        d3     = self.d3(d2, s2)
        d4     = self.d4(d3, s1)
        return self.out(d4)



def load_model(path: str) -> Unet_model:
    model = Unet_model().to(DEVICE)
    if not os.path.exists(path):
        log.warning(f"Weight file '{path}' not found — model will give random outputs.")
        log.warning("Train first with train_final.py or set MODEL_PATH env variable.")
    else:
        state = torch.load(path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
        log.info(f"Loaded weights from {path}")
    model.eval()
    return model



MODEL = load_model(MODEL_PATH)


def image_to_slice(pil_img: Image.Image) -> tuple[np.ndarray, tuple[int, int]]:
    
    orig_size = pil_img.size   

    
    gray = pil_img.convert('L')

    
    w, h = gray.size
    if max(w, h) > MAX_IMG_PX:
        scale = MAX_IMG_PX / max(w, h)
        gray  = gray.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        log.info(f"Resized {w}×{h} → {gray.size[0]}×{gray.size[1]}")

    arr = np.array(gray, dtype=np.float32) / 255.0   # shape (H, W), [0,1]
    return arr, orig_size


def slice_to_tensor(preprocessed: np.ndarray) -> torch.Tensor:
    
    t = torch.tensor(preprocessed, dtype=torch.float32)
    return t.unsqueeze(0).unsqueeze(0).to(DEVICE)



def run_inference(slice_2d: np.ndarray) -> np.ndarray:
    
    
    preprocessed = preprocess_slice_test(slice_2d)
    log.info(f"Preprocessed  shape={preprocessed.shape}  "
             f"min={preprocessed.min():.3f}  max={preprocessed.max():.3f}")

        
    x = slice_to_tensor(preprocessed)
    with torch.no_grad():
        logits = MODEL(x)                    # (1, 4, H, W)

    
    labels = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    log.info(f"Labels        shape={labels.shape}  "
             f"unique={np.unique(labels).tolist()}")
    return labels


# ══════════════════════════════════════════════════════════════
# METRICS AND CLINICAL INDICATORS
# ══════════════════════════════════════════════════════════════

def compute_metrics(labels: np.ndarray) -> dict:
    """Count pixels per class and compute area metrics."""
    total = labels.size
    lv    = int(np.sum(labels == 3))
    rv    = int(np.sum(labels == 1))
    myo   = int(np.sum(labels == 2))
    bg    = int(np.sum(labels == 0))

    cardiac = lv + rv + myo
    return {
        'lv':          lv,
        'rv':          rv,
        'myo':         myo,
        'bg':          bg,
        'total':       total,
        'cardiac':     cardiac,
        'lv_pct':      round(lv  / max(total, 1) * 100, 2),
        'rv_pct':      round(rv  / max(total, 1) * 100, 2),
        'myo_pct':     round(myo / max(total, 1) * 100, 2),
        'lv_rv_ratio': round(lv  / max(rv, 1),  3),
        'myo_lv_ratio':round(myo / max(lv, 1),  3),
    }


def compute_indicators(m: dict) -> dict:
  
    lv  = m['lv']
    rv  = m['rv']
    myo = m['myo']
    cardiac = max(m['cardiac'], 1)

    lv_frac    = lv  / cardiac
    myo_lv_rat = myo / max(lv, 1)
    rv_lv_rat  = rv  / max(lv, 1)

    def level(val, low, high):
        if val >= high: return 'HIGH'
        if val >= low:  return 'MODERATE'
        return 'LOW'

    return {
        'dcm':      level(lv_frac,    0.40, 0.55),
        'hcm':      level(myo_lv_rat, 0.50, 0.70),
        'rv_enlarg':level(rv_lv_rat,  0.85, 1.20),
        'lv_rv_ratio': round(rv_lv_rat, 3),
        'myo_lv_ratio':round(myo_lv_rat, 3),
        'lv_frac':  round(lv_frac, 3),
        'note': 'Heuristic estimates — not a clinical diagnosis.',
    }




LABEL_COLORS = {
    0: (15,  23,  42,   0),    # BG  — fully transparent
    1: (245, 158,  11, 200),   # RV  — amber
    2: ( 16, 185, 129, 200),   # MYO — green
    3: (239,  68,  68, 200),   # LV  — red
}

def labels_to_overlay_png(labels: np.ndarray,
                           orig_gray_arr: np.ndarray,
                           orig_size: tuple[int,int]) -> str:
    
    H, W = labels.shape

    
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
   
    gray_u8 = (np.clip(orig_gray_arr, 0, 1) * 255).astype(np.uint8)
    
    for c in range(3):
        rgba[:, :, c] = gray_u8
    rgba[:, :, 3] = 255   

    
    for label, color in LABEL_COLORS.items():
        if label == 0:
            continue
        mask = labels == label
        alpha = color[3] / 255.0
        for c, cv in enumerate(color[:3]):
            rgba[:, :, c][mask] = np.clip(
                rgba[:, :, c][mask] * (1 - alpha) + cv * alpha, 0, 255
            ).astype(np.uint8)

    # Draw 1-pixel contour for each class boundary
    for label in [1, 2, 3]:
        color = LABEL_COLORS[label]
        mask  = (labels == label).astype(np.uint8)
        # Simple edge: pixel differs from any neighbour
        up    = np.pad(mask[1:,  :], ((0,1),(0,0)), 'edge')
        down  = np.pad(mask[:-1,:], ((1,0),(0,0)), 'edge')
        left  = np.pad(mask[:, 1:], ((0,0),(0,1)), 'edge')
        right = np.pad(mask[:,:-1], ((0,0),(1,0)), 'edge')
        edge  = ((up != mask) | (down != mask) |
                 (left != mask) | (right != mask)) & (mask == 1)
        for c, cv in enumerate(color[:3]):
            rgba[:, :, c][edge] = cv
        rgba[:, :, 3][edge] = 255

    # Convert to PIL and encode
    pil_out = Image.fromarray(rgba, 'RGBA')

    # Resize back to original uploaded image dimensions for display
    orig_w, orig_h = orig_size
    if (pil_out.width, pil_out.height) != (orig_w, orig_h):
        pil_out = pil_out.resize((orig_w, orig_h), Image.NEAREST)

    buf = io.BytesIO()
    pil_out.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')




@app.route('/')
def index():
    """Serve the frontend."""
    return render_template('index.html')


@app.route('/health')
def health():
    return jsonify({
        'status':     'ok',
        'device':     str(DEVICE),
        'model_path': MODEL_PATH,
        'model_loaded': os.path.exists(MODEL_PATH),
    })


@app.route('/predict', methods=['POST'])
def predict():
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image field in request'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    try:
        
        pil_img = Image.open(file.stream)
        log.info(f"Received image  mode={pil_img.mode}  size={pil_img.size}")

        
        slice_2d, orig_size = image_to_slice(pil_img)

        
        labels = run_inference(slice_2d)

       
        metrics    = compute_metrics(labels)
        indicators = compute_indicators(metrics)

        
        overlay_b64 = labels_to_overlay_png(labels, slice_2d, orig_size)

        return jsonify({
            'overlay_png': overlay_b64,
            'labels':      labels.tolist(),
            'metrics':     metrics,
            'indicators':  indicators,
            'shape':       list(labels.shape),
            'device':      str(DEVICE),
        })

    except Exception as exc:
        log.error(traceback.format_exc())
        return jsonify({'error': str(exc)}), 500




if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    log.info(f"Starting CMRI_QA1.0 Flask server on http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
