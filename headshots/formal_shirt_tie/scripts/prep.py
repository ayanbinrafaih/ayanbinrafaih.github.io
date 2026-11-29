import numpy as np, cv2, torch, json, glob, os
from PIL import Image
from rembg import remove, new_session
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from pymatting import estimate_foreground_ml

OUT = "/private/tmp/claude-501/work"; os.makedirs(OUT, exist_ok=True)
img = Image.open("/private/tmp/claude-501/site/profile.jpg").convert("RGB")
W, H = img.size  # 634x951
# distortion-free 4:5 crop: full width, 792 tall
y0 = 62
crop = img.crop((0, y0, W, y0 + 792))
CW, CH = 768, 960
crop = crop.resize((CW, CH), Image.LANCZOS)
crop.save(f"{OUT}/crop.png")

# matte
sess = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
cut = remove(crop, session=sess, alpha_matting=True,
             alpha_matting_foreground_threshold=240,
             alpha_matting_background_threshold=15,
             alpha_matting_erode_size=12)
alpha = np.asarray(cut)[..., 3].astype(np.float32) / 255
alpha = cv2.erode((alpha * 255).astype(np.uint8), np.ones((3, 3), np.uint8), 1) / 255.0
alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 1.0)
np.save(f"{OUT}/alpha.npy", alpha)
fg = np.clip(estimate_foreground_ml(np.asarray(crop).astype(np.float32) / 255, alpha), 0, 1)
np.save(f"{OUT}/fg.npy", fg.astype(np.float32))

# face parsing
p = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--jonathandinu--face-parsing/snapshots/*"))[0]
proc = SegformerImageProcessor.from_pretrained(p)
model = SegformerForSemanticSegmentation.from_pretrained(p).eval()
with torch.no_grad():
    inp = proc(images=crop, return_tensors="pt")
    lg = model(**inp).logits
    lg = torch.nn.functional.interpolate(lg, size=(CH, CW), mode="bilinear", align_corners=False)
    lab = lg.argmax(1)[0].numpy().astype(np.uint8)
np.save(f"{OUT}/labels.npy", lab)
print(model.config.id2label)
pal = np.random.default_rng(3).integers(40, 255, (19, 3)).astype(np.uint8)
vis = (0.5 * np.asarray(crop) + 0.5 * pal[lab]).astype(np.uint8)
Image.fromarray(vis).save(f"{OUT}/labels_vis.png")
