import sys, numpy as np, cv2
from PIL import Image, ImageFilter
from rembg import remove, new_session
from pymatting import estimate_foreground_ml

src, outdir = sys.argv[1], sys.argv[2]
img = Image.open(src).convert("RGB")
W, H = img.size

# 1. matte (BiRefNet portrait if available, else isnet)
sess = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
cut = remove(img, session=sess, alpha_matting=True,
             alpha_matting_foreground_threshold=240,
             alpha_matting_background_threshold=15,
             alpha_matting_erode_size=12)
alpha = np.asarray(cut)[...,3].astype(np.float32) / 255.0

# 2. upscale 2x (Lanczos) before editing
S = 2
img2 = img.resize((W*S, H*S), Image.LANCZOS)
alpha2 = cv2.resize(alpha, (W*S, H*S), interpolation=cv2.INTER_CUBIC)
alpha2 = np.clip(alpha2, 0, 1)
# tighten matte slightly to kill halo, then feather a hair
alpha2 = cv2.erode((alpha2*255).astype(np.uint8), np.ones((3,3),np.uint8), 1)/255.0
alpha2 = cv2.GaussianBlur(alpha2.astype(np.float32), (0,0), 1.2)

rgb = np.asarray(img2).astype(np.float32)/255.0
# remove background colour spill from edges
fg = estimate_foreground_ml(rgb, alpha2)
fg = np.clip(fg, 0, 1)

# 3. retouch the subject
def retouch(fg, alpha):
    u8 = (fg*255).astype(np.uint8)
    # gentle skin smoothing (frequency-separation-ish) restricted to skin-toned, mid areas
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycc, (40,138,90), (255,180,135)).astype(np.float32)/255.0
    skin = cv2.GaussianBlur(skin, (0,0), 6) * alpha
    smooth = cv2.bilateralFilter(u8, 9, 28, 9).astype(np.float32)/255.0
    low = cv2.GaussianBlur(fg, (0,0), 3)
    high = fg - low
    soft = low + high*0.55                      # keep 55% of fine texture
    soft = soft*0.5 + smooth*0.5
    m = (skin*0.7)[...,None]
    out = fg*(1-m) + soft*m
    # tone: lift shadows a little, soft S-curve, slight warmth
    out = np.clip(out, 0, 1)
    out = out**0.95
    out = out + 0.12*(out-0.5)*(1-np.abs(out-0.5)*2)  # mild contrast
    out[...,0] *= 0.995; out[...,2] *= 1.005
    # local sharpening (unsharp) for detail after upscale
    blur = cv2.GaussianBlur(out, (0,0), 2.0)
    out = np.clip(out + 0.55*(out-blur), 0, 1)
    return out

fgr = retouch(fg, alpha2)

# 4. face-aware crop (head+shoulders, 4:5). source face ~ x 300, y 400 (orig px)
def crop_box(aspect, cx, top, height):
    h = height; w = h*aspect
    x0 = cx - w/2; y0 = top
    return [int(v*S) for v in (x0, y0, x0+w, y0+h)]

def background(w, h, kind):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w*0.5, h*0.38
    d = np.sqrt(((xx-cx)/(w*0.75))**2 + ((yy-cy)/(h*0.8))**2)
    d = np.clip(d, 0, 1)[...,None]
    if kind == "warm":      # matches site light theme
        c0, c1 = np.array([248,244,236]), np.array([212,205,194])
    elif kind == "slate":   # classic corporate
        c0, c1 = np.array([108,118,132]), np.array([46,52,62])
    else:                   # charcoal, matches site dark theme
        c0, c1 = np.array([74,70,64]), np.array([29,27,24])
    bg = (c0*(1-d) + c1*d)/255.0
    noise = np.random.default_rng(1).normal(0, 0.004, (h,w,1))
    return np.clip(bg + noise, 0, 1).astype(np.float32)

variants = {
    "warm":     dict(),
    "slate":    dict(),
    "charcoal": dict(),
}
fgr_img, a = fgr, alpha2[...,None]
for name in variants:
    for tag, aspect, top, height in (("portrait", 0.8, 70, 830), ("square", 1.0, 90, 700)):
        x0,y0,x1,y1 = crop_box(aspect, 300, top, height)
        # pad if crop exceeds bounds
        x0 = max(0, x0); x1 = min(W*S, x1)
        y1 = min(H*S, y1)
        f = fgr_img[y0:y1, x0:x1]; al = a[y0:y1, x0:x1]
        bg = background(f.shape[1], f.shape[0], name)
        comp = f*al + bg*(1-al)
        # subtle vignette to focus on face
        h, w = comp.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        v = 1 - 0.10*np.clip(np.sqrt(((xx-w/2)/(w/2))**2+((yy-h*0.42)/(h/2))**2)-0.55,0,1)
        comp = np.clip(comp*v[...,None], 0, 1)
        im = Image.fromarray((comp*255).astype(np.uint8))
        tw = 1200 if tag=="portrait" else 1200
        th = int(tw/aspect)
        im = im.resize((tw, th), Image.LANCZOS)
        im.save(f"{outdir}/headshot_{name}_{tag}.jpg", quality=95, subsampling=0)
        print("saved", name, tag, im.size)
