import numpy as np, cv2
from PIL import Image
WK="/private/tmp/claude-501/work"; OUT="/private/tmp/claude-501/final"
import os; os.makedirs(OUT, exist_ok=True)
img=np.asarray(Image.open(f"{WK}/hair_s1_st45.png").convert("RGB")).astype(np.float32)/255
alpha=np.load(f"{WK}/alpha.npy"); H,W=alpha.shape
a=cv2.erode((alpha*255).astype(np.uint8),np.ones((3,3),np.uint8),1)/255.0
a=cv2.GaussianBlur(a.astype(np.float32),(0,0),0.8)[...,None]
def backdrop(c0,c1,cy=.38):
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    d=np.clip(np.sqrt(((xx-W*.5)/(W*.8))**2+((yy-H*cy)/(H*.85))**2),0,1)[...,None]
    return ((np.array(c0)*(1-d)+np.array(c1)*d)/255).astype(np.float32)
a_sw=a.copy()
er=cv2.erode(a[...,0],cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)),1)
a_sw[:560,:,0]=er[:560]
a_sw[:560,:,0]=np.clip((a_sw[:560,:,0]-0.15)/0.7,0,1)
old=backdrop([247,250,255],[150,182,224])
variants={"white_blue":backdrop([250,252,255],[170,198,232]),
          "blue":backdrop([226,236,250],[88,128,190])}
for name,bg in variants.items():
    im=img+(1-a_sw)*(bg-old)                     # swap backdrop only
    im=np.clip(im,0,1)
    # light tone + sharpening after upscale
    big=cv2.resize(im,(1200,1500),interpolation=cv2.INTER_LANCZOS4)
    bl=cv2.GaussianBlur(big,(0,0),1.6); big=np.clip(big+0.45*(big-bl),0,1)
    big=np.clip(0.5+(big-0.5)*1.04,0,1)
    p=Image.fromarray((big*255).astype(np.uint8))
    p.save(f"{OUT}/headshot_{name}_portrait.jpg",quality=95,subsampling=0)
    p.crop((0,40,1200,1240)).save(f"{OUT}/headshot_{name}_square.jpg",quality=95,subsampling=0)
print("ok")
