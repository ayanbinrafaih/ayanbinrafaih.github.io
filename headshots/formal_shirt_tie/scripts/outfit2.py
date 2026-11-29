import numpy as np, cv2, torch, sys
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline

WK = "/private/tmp/claude-501/work"
alpha = np.load(f"{WK}/alpha.npy"); fg = np.load(f"{WK}/fg.npy"); lab = np.load(f"{WK}/labels.npy")
H, W = alpha.shape
args = sys.argv[1:]
strength = float(args[0]); seeds = [int(s) for s in args[1:]]

def backdrop(w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.clip(np.sqrt(((xx - w*.5)/(w*.8))**2 + ((yy - h*.38)/(h*.85))**2), 0, 1)[..., None]
    c0, c1 = np.array([247, 250, 255]), np.array([150, 182, 224])
    return ((c0*(1-d) + c1*d)/255).astype(np.float32)
bg = backdrop(W, H)
a3 = alpha[..., None]
neutral = np.full_like(bg, 0.92)
base = fg*a3 + neutral*(1-a3)

# ---------- geometry (768x960 canvas, neck centre x~376) ----------
A, B, C   = (258, 604), (372, 718), (318, 806)       # left collar wing: top, inner-bottom, tip
A2, B2, C2 = (494, 604), (382, 718), (436, 806)      # right collar wing
skin_poly = np.array([(266, 520), (486, 520), A2, B2, (377, 726), B, A], np.int32)

face = np.isin(lab, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]).astype(np.uint8)
face[600:] = 0                                      # face stuff only above the collar
keep = face.copy()
cv2.fillPoly(keep, [skin_poly], 1)
keep = cv2.dilate(keep, np.ones((3, 3), np.uint8), 1)
subj = cv2.dilate((alpha > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8), 1)
mask = subj.copy(); mask[keep > 0] = 0
mask[:540] = 0
mask[:606, 252:500] = 0                              # leave neck sides untouched
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

# ---------- hand-drawn draft: white shirt + navy tie ----------
S = 4
def canvas(): return np.zeros((H*S, W*S), np.uint8)
def poly(pts, c=None):
    c = c if c is not None else canvas()
    cv2.fillPoly(c, [np.array([(x*S, y*S) for x, y in pts], np.int32)], 255, cv2.LINE_AA)
    return c
def down(c): return cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)/255

draft = base.copy()
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
shirt_col = 0.94 - 0.10*np.clip(np.abs(xx-W/2)/(W/2), 0, 1) - 0.05*np.clip((yy-670)/260, 0, 1)
shirt = np.repeat(shirt_col[..., None], 3, 2)
shirt[..., 2] += 0.01
m3 = mask[..., None].astype(np.float32)
draft = draft*(1-m3) + shirt*m3
# collar wings (slightly brighter, outlined)
for tri in ([A, B, C], [A2, B2, C2]):
    w = down(poly(tri)); out = down(cv2.dilate(poly(tri), np.ones((4, 4), np.uint8)))
    edge = np.clip(out - w, 0, 1)[..., None]
    draft = draft*(1-w[..., None]) + np.array([0.98, 0.98, 0.99])*w[..., None]
    draft = draft*(1-edge*0.6) + np.array([0.62, 0.64, 0.68])*edge*0.6
# shadow on shirt just under the chin/collar inner edge
for p1, p2 in ((A, B), (A2, B2)):
    c = canvas(); cv2.line(c, (p1[0]*S, p1[1]*S), (p2[0]*S, p2[1]*S), 255, 14, cv2.LINE_AA)
    sh = cv2.GaussianBlur(down(c), (0, 0), 3)[..., None]
    draft = draft*(1 - 0.25*sh*m3)
# tie: knot + blade
navy = np.array([0.045, 0.065, 0.17])
knot = poly([(344, 706), (410, 706), (402, 760), (352, 760)])
blade = poly([(356, 751), (398, 751), (432, 1000), (322, 1000)])
tie = np.clip(down(knot) + down(blade), 0, 1)[..., None]
draft = draft*(1-tie) + navy*tie
draft = np.clip(draft, 0, 1)
Image.fromarray((draft*255).astype(np.uint8)).save(f"{WK}/draft.png")
Image.fromarray(mask*255).save(f"{WK}/mask_outfit.png")

# ---------- SD refine ----------
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "sd-legacy/stable-diffusion-inpainting", torch_dtype=torch.float32, variant="fp16",
    safety_checker=None, requires_safety_checker=False).to("mps")
pipe.enable_attention_slicing()
prompt = ("professional corporate headshot of a man in a plain solid white dress shirt with a crisp collar "
          "and a solid very dark navy blue-black tie, soft studio lighting, realistic fabric folds, photorealistic")
neg = "patterned, striped, checkered, dots, blue shirt, jacket, blazer, hoodie, zipper, deformed, blurry, text, logo, low quality, bow tie"
init = Image.fromarray((draft*255).astype(np.uint8))
m = Image.fromarray(cv2.GaussianBlur(mask*255, (0, 0), 2))
mf = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)[..., None]
a_fin = cv2.erode((alpha*255).astype(np.uint8), np.ones((3, 3), np.uint8), 1)/255.0
a_fin = a_fin.astype(np.float32)
a_fin = cv2.GaussianBlur(a_fin, (0, 0), 0.8)[..., None]
for s in seeds:
    g = torch.Generator("cpu").manual_seed(s)
    r = pipe(prompt=prompt, negative_prompt=neg, image=init, mask_image=m, height=H, width=W,
             num_inference_steps=40, guidance_scale=6.0, strength=strength, generator=g).images[0]
    out = np.asarray(r).astype(np.float32)/255*mf + draft*(1-mf)
    out = out*a_fin + bg*(1-a_fin)
    u8 = (np.clip(out, 0, 1)*255).astype(np.uint8)
    # repair dark jacket-fringe pixels along the neck sides
    luma = u8.mean(2)
    fix = np.zeros((H, W), np.uint8)
    band = np.zeros((H, W), bool); band[545:612, 244:270] = True; band[545:612, 484:506] = True
    fix[(luma < 120) & band & (lab != 13)] = 255
    fix = cv2.dilate(fix, np.ones((3, 3), np.uint8), 1)
    pass  # fringe repair disabled
    Image.fromarray(u8).save(f"{WK}/o2_s{s}_st{int(strength*100)}.png")
    print("saved", s, flush=True)
# also the un-refined draft on the final backdrop
out = draft*a_fin + bg*(1-a_fin)
Image.fromarray((np.clip(out, 0, 1)*255).astype(np.uint8)).save(f"{WK}/o2_draft.png")
