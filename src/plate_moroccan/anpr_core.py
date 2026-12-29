"""Deux détecteurs indépendants : plaques -> caractères -> transcription."""
from pathlib import Path
import re, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHARACTER_MAP = {
    **{str(i):str(i) for i in range(10)},
    "W":"W", "ar_alef":"أ", "ar_ba":"ب", "ar_dal":"د",
    "ar_ta_emphatic":"ط", "ar_ha":"ه", "ar_waw":"و", "ar_ya":"ي",
}
LETTERS = "أبدهطوي"
PLATE_NAMES = {"lp", "plate", "plates", "license plate", "licence plate",
               "license plates", "licence plates", "licenseplate", "licenceplate",
               "number plate", "moroccan anpr", "plaque", "plaque immatriculation",
               "matricule", "plaque d'immatriculation", "plaque d’immatriculation"}

def class_key(n):
    return re.sub(r"[_-]+", " ", str(n).strip().lower())

def model_names(model):
    raw = model.names
    return {int(k):str(v) for k,v in raw.items()} if isinstance(raw,dict) else dict(enumerate(raw))

def get_model(weights):
    from ultralytics import YOLO
    p = Path(weights)
    if not p.is_file():
        raise FileNotFoundError(f"Poids introuvables : {p}")
    return YOLO(str(p))  # seulement les checkpoints entraînés de confiance

def device_auto():
    import torch
    return 0 if torch.cuda.is_available() else "cpu"

def read_fields(text):
    # Contrôle de plausibilité limité au périmètre du dataset, sans inventer de caractères.
    m = re.fullmatch(r"([0-9]{1,5})(["+LETTERS+r"])([0-9]{1,2})",text)
    if m:
        a,b,c=m.groups()
        return a,b,c,f"{a} | {b} | {c}",True
    m = re.fullmatch(r"([0-9]{6})(WW)",text)
    if m:
        a,b=m.groups()
        return a,b,"",f"{a} | {b}",True
    return "","","",text,False

def decode_hits(hits, threshold):
    kept=sorted((h for h in hits if h["confidence"]>=threshold),
                key=lambda h:(h["box"][0]+h["box"][2])/2)
    text="".join(h["char"] for h in kept)
    number,letter,region,formatted,valid=read_fields(text)
    score=float(np.mean([h["confidence"] for h in kept])) if kept else 0.0
    return dict(text=text,number=number,letter=letter,region=region,formatted=formatted,
                plausible=valid,ocr=score,characters=kept,
                status="Format plausible" if valid else "À vérifier" if text else "Non lue")

def as_image(rgb):
    if isinstance(rgb,Image.Image):
        return rgb.convert("RGB")
    return Image.fromarray(np.asarray(rgb,dtype=np.uint8)).convert("RGB")

def box_coords(box,w,h):
    a,b,c,d=box.xyxy[0].detach().cpu().tolist()
    return (max(0,int(np.floor(a))),max(0,int(np.floor(b))),
            min(w,int(np.ceil(c))),min(h,int(np.ceil(d))))

class CharacterReader:
    def __init__(self,weights=None,device=None,imgsz=640,model=None):
        self.device=device_auto() if device is None else device
        self.model=get_model(weights) if model is None else model
        self.names=model_names(self.model)
        if getattr(self.model,"task","detect")!="detect" or set(self.names.values())!=set(CHARACTER_MAP):
            raise ValueError(f"Poids incorrects : attendu le YOLO caractères 18 classes, obtenu {self.names}")
        self.imgsz=imgsz

    def hits(self,crop,min_conf=0.1):
        im=as_image(crop)
        w,h=im.size
        if min(w,h)<4:
            return []
        # NMS agnostique pour éviter deux classes concurrentes sur le même glyphe.
        result=self.model.predict(im,imgsz=self.imgsz,device=self.device,conf=float(min_conf),
                                  iou=0.50,agnostic_nms=True,max_det=32,verbose=False)[0]
        hits=[]
        for box in result.boxes:
            coords=box_coords(box,w,h)
            if coords[2]<=coords[0] or coords[3]<=coords[1]:
                continue
            name=self.names[int(box.cls.item())]
            hits.append(dict(box=coords,char=CHARACTER_MAP[name],confidence=float(box.conf.item())))
        return hits

    def read(self,crop,threshold=0.25):
        return decode_hits(self.hits(crop,min_conf=threshold),threshold)

def _font(size):
    for p in [Path("C:/Windows/Fonts/arial.ttf"),
              Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
              Path("DejaVuSans.ttf")]:
        try:
            return ImageFont.truetype(str(p),size,layout_engine=ImageFont.Layout.BASIC)
        except (OSError,AttributeError):
            pass
    return ImageFont.load_default()

def overlay(draw,x,y,text,color,font,w,h):
    try: b=draw.textbbox((0,0),text,font=font)
    except (UnicodeError,ValueError):
        text=text.encode("ascii","replace").decode()
        b=draw.textbbox((0,0),text,font=font)
    tw,th=b[2]-b[0]+8,b[3]-b[1]+8
    x=max(0,min(x,w-tw));y=max(0,min(y,h-th))
    draw.rectangle((x,y,min(w,x+tw),min(h,y+th)),fill="#102434")
    draw.text((x+4,y+4-b[1]),text,fill=color,font=font)

def annotate_characters(crop,rows):
    img=as_image(crop)
    w,h=img.size;draw=ImageDraw.Draw(img);font=_font(max(12,min(24,w//25)))
    for d in rows:
        x1,y1,x2,y2=d["box"]
        draw.rectangle(d["box"],outline="#35E5A0",width=max(1,w//350))
        overlay(draw,x1,max(0,y1-20),f'{d["char"]}',"#35E5A0",font,w,h)
    return np.asarray(img)

class ANPR:
    def __init__(self,plate_weights=None,char_weights=None,device=None,
                 plate_model=None,char_model=None,char_imgsz=640):
        self.device=device_auto() if device is None else device
        self.detector=get_model(plate_weights) if plate_model is None else plate_model
        names=model_names(self.detector)
        if getattr(self.detector,"task","detect")!="detect" or not names or any(
            class_key(n) not in PLATE_NAMES for n in names.values()):
            raise ValueError(f"Le premier modèle doit détecter la plaque entière, pas les caractères : {names}")
        self.reader=CharacterReader(char_weights,self.device,char_imgsz,char_model)

    def predict(self,rgb,conf=0.45,char_conf=0.25):
        start=time.perf_counter()
        image=as_image(rgb);w,h=image.size
        yolo=self.detector.predict(image,imgsz=640,device=self.device,conf=float(conf),
                                  iou=.5,agnostic_nms=True,max_det=12,verbose=False)[0]
        rows=[]
        for box in yolo.boxes:
            x1,y1,x2,y2=box_coords(box,w,h)
            if x2-x1<4 or y2-y1<4: continue
            # Petite marge à la plaque pour ne pas couper les caractères de bord.
            px=max(1,round((x2-x1)*.025));py=max(1,round((y2-y1)*.05))
            crop=np.asarray(image.crop((max(0,x1-px),max(0,y1-py),min(w,x2+px),min(h,y2+py))))
            r=self.reader.read(crop,char_conf)
            rows.append(dict(id=len(rows)+1,box=(x1,y1,x2,y2),detection=float(box.conf.item()),
                             crop=crop,annotated_crop=annotate_characters(crop,r["characters"]),**r))
        draw=ImageDraw.Draw(image);font=_font(max(16,min(34,w//40)))
        for r in rows:
            x1,y1,x2,y2=r["box"];color="#35E5A0" if r["plausible"] else "#FFC65B"
            draw.rectangle(r["box"],outline=color,width=max(2,w//320))
            overlay(draw,x1,max(0,y1-30),f'#{r["id"]} {r["formatted"] or "?"}  {r["detection"]:.0%}',
                    color,font,w,h)
        return np.asarray(image),rows,time.perf_counter()-start
