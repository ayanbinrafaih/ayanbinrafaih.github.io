import numpy as np, cv2, torch, sys
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline

WK = "/private/tmp/claude-501/work"
img = Image.open(f"{WK}/outfit_final.png").convert("RGB")
lab = np.load(f"{WK}/labels.npy"); alpha = np.load(f"{WK}/alpha.npy")
H, W = lab.shape
strength = float(sys.argv[1]); seeds = [int(s) for s in sys.argv[2:]]

hair = (lab == 13).astype(np.uint8)
hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
mask = cv2.dilate(hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), 1)
# never touch face features: skin, nose, eyes, glasses, brows, ears, mouth
feat = np.isin(lab, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).astype(np.uint8)
feat = cv2.dilate(feat, np.ones((3, 3), np.uint8), 1)
mask[feat > 0] = 0
mask[560:] = 0
mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)
mask = (mask > 0.3).astype(np.uint8)
Image.fromarray(mask*255).save(f"{WK}/mask_hair.png")

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "sd-legacy/stable-diffusion-inpainting", torch_dtype=torch.float32, variant="fp16",
    safety_checker=None, requires_safety_checker=False).to("mps")
pipe.enable_attention_slicing()
prompt = ("professional headshot, neatly groomed short dark brown hair, clean side-swept hairstyle, "
          "smooth combed hair, no flyaway strands, well styled, photorealistic, sharp hair detail")
neg = "messy hair, flyaway hair, frizz, unkempt, bald, hat, deformed, blurry, wig, green, glasses frames, extra hair"
m = Image.fromarray(cv2.GaussianBlur(mask*255, (0, 0), 2))
mf = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)[..., None]
arr = np.asarray(img).astype(np.float32)/255
for s in seeds:
    g = torch.Generator("cpu").manual_seed(s)
    r = pipe(prompt=prompt, negative_prompt=neg, image=img, mask_image=m, height=H, width=W,
             num_inference_steps=40, guidance_scale=6.5, strength=strength, generator=g).images[0]
    out = np.asarray(r).astype(np.float32)/255*mf + arr*(1-mf)
    Image.fromarray((np.clip(out, 0, 1)*255).astype(np.uint8)).save(f"{WK}/hair_s{s}_st{int(strength*100)}.png")
    print("saved", s, flush=True)
