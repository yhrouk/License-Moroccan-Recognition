"""Gradio local : image, vidéo et webcam avec deux YOLOv8."""
from pathlib import Path
import csv,json,math,os,subprocess,tempfile,threading,time
import cv2
import gradio as gr
import imageio_ffmpeg
from anpr_core import ANPR

ROOT=Path(__file__).resolve().parent

PROJECT_ROOT=ROOT.parent.parent
PLATE=Path(os.environ.get("ANPR_PLATE_WEIGHTS",str(PROJECT_ROOT/"models"/"plate_detector.pt")))
CHAR=Path(os.environ.get("ANPR_CHAR_WEIGHTS",str(PROJECT_ROOT/"models"/"character_detector.pt")))
for p in (PLATE,CHAR):
    if not p.is_file():raise SystemExit(f"Copie les poids entraînés à côté de app.py : {p.name}")
CHAR_CONF=.25
if (ROOT/"character_config.json").is_file():
    CHAR_CONF=float(json.loads((ROOT/"character_config.json").read_text())["threshold"])
engine=ANPR(PLATE,CHAR)
LOCK=threading.Lock()
HEADERS=["#","Numéro","Lettre","Région","Lecture brute","YOLO plaque","Confiance caract.","Statut"]
def table(rows):
    return [[r["id"],r["number"],r["letter"],r["region"],r["text"] or "—",
             f'{r["detection"]:.1%}',f'{r["ocr"]:.1%}',r["status"]] for r in rows]
def infer(rgb,pconf,cconf):
    with LOCK:return engine.predict(rgb,conf=pconf,char_conf=cconf)
def image_run(rgb,pconf,cconf):
    if rgb is None:return None,[],[],"Ajoute une photo."
    annotated,rows,elapsed=infer(rgb,pconf,cconf)
    return annotated,table(rows),[(r["annotated_crop"],f'#{r["id"]} · {r["formatted"] or "Non lue"}') for r in rows],f"{len(rows)} plaque(s) · {elapsed:.2f} s"
def live_run(rgb,pconf,cconf):
    if rgb is None:return None,[],"Démarre la caméra."
    annotated,rows,elapsed=infer(rgb,pconf,cconf)
    return annotated,table(rows),f"{len(rows)} plaque(s) · {elapsed:.2f} s / image"
def video_run(path,pconf,cconf,stride,seconds,progress=gr.Progress()):
    if not path:raise gr.Error("Ajoute une vidéo.")
    if isinstance(path,(list,tuple)):path=path[0]
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release();raise gr.Error("Vidéo non lisible.")
    stride,seconds=int(stride),int(seconds)
    fps=cap.get(cv2.CAP_PROP_FPS);fps=fps if math.isfinite(fps) and fps>0 else 25.
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));limit=min(n,math.ceil(seconds*fps)) if n>0 else math.ceil(seconds*fps)
    tmp=Path(tempfile.mkdtemp(prefix="double_anpr_"));avi=tmp/"analysis.avi";mp4=tmp/"analysis.mp4";report=tmp/"lectures.csv"
    writer=None;processed=total=0;start=time.perf_counter()
    try:
        with report.open("w",encoding="utf-8-sig",newline="") as f:
            log=csv.writer(f);log.writerow(["time_s","frame","plate_id","number","letter","region","text","plate_conf","char_mean_conf","status"])
            for i in range(limit):
                ok,frame=cap.read()
                if not ok:break
                if i%stride:continue
                im,rows,_=infer(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),pconf,cconf)
                if writer is None:
                    h,w=im.shape[:2];ow,oh=w-w%2,h-h%2
                    writer=cv2.VideoWriter(str(avi),cv2.VideoWriter_fourcc(*"MJPG"),fps/stride,(ow,oh))
                    if not writer.isOpened():raise gr.Error("Écriture vidéo impossible.")
                writer.write(cv2.cvtColor(im[:oh,:ow],cv2.COLOR_RGB2BGR))
                for r in rows:log.writerow([round(i/fps,3),i,r["id"],r["number"],r["letter"],r["region"],r["text"],r["detection"],r["ocr"],r["status"]])
                processed+=1;total+=len(rows)
                progress((i+1)/max(1,limit),desc=f"{processed} images traitées")
    finally:
        cap.release()
        if writer is not None:writer.release()
    if not processed:raise gr.Error("Aucune image lisible.")
    r=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-i",str(avi),"-an","-c:v","libx264","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(mp4)],capture_output=True,text=True)
    if r.returncode or not mp4.is_file():raise gr.Error("Conversion MP4 impossible : "+r.stderr[-200:])
    avi.unlink(missing_ok=True)
    return str(mp4),str(report),f"{processed} images · {total} détections cumulées · {time.perf_counter()-start:.1f} s"

with gr.Blocks(title="Moroccan ANPR · Dual YOLOv8",theme=gr.themes.Soft(primary_hue="emerald",neutral_hue="slate"),
               css=".gradio-container{max-width:1200px!important;margin:auto!important}",delete_cache=(3600,3600)) as demo:
    gr.Markdown("# Moroccan ANPR\nDétection de plaques et lecture des caractères · Deux YOLOv8")
    gr.Markdown(f"**Calcul :** {'GPU CUDA' if engine.device==0 else 'CPU'}")
    with gr.Row():
        pc=gr.Slider(.15,.9,value=.45,step=.05,label="Confiance minimale plaque")
        cc=gr.Slider(.10,.70,value=CHAR_CONF,step=.05,label="Confiance minimale caractère")
    with gr.Tab("Image"):
        with gr.Row():
            im=gr.Image(sources=["upload"],type="numpy",label="Image du véhicule")
            out=gr.Image(label="Résultat",interactive=False)
        b=gr.Button("Analyser",variant="primary")
        stat=gr.Textbox(label="Temps et détections",interactive=False)
        tab=gr.Dataframe(headers=HEADERS,interactive=False,wrap=True)
        crops=gr.Gallery(label="Caractères détectés sur les plaques",columns=3,object_fit="contain")
        b.click(image_run,[im,pc,cc],[out,tab,crops,stat],concurrency_id="inference",concurrency_limit=1)
    with gr.Tab("Vidéo"):
        gr.Markdown("Analyse par images échantillonnées ; vidéo exportée sans audio.")
        with gr.Row():
            vi=gr.Video(sources=["upload"],label="Vidéo")
            vo=gr.Video(label="Vidéo annotée",interactive=False)
        with gr.Row():
            stride=gr.Slider(1,15,value=5,step=1,label="Analyser 1 image sur N")
            seconds=gr.Slider(5,120,value=20,step=5,label="Durée analysée (s)")
        vb=gr.Button("Analyser la vidéo",variant="primary")
        vs=gr.Textbox(label="Résultat",interactive=False)
        report=gr.File(label="Lectures CSV")
        vb.click(video_run,[vi,pc,cc,stride,seconds],[vo,report,vs],concurrency_id="inference",concurrency_limit=1)
    with gr.Tab("Webcam"):
        gr.Markdown("Autoriser la caméra, puis démarrer la capture. La cadence dépend du matériel.")
        with gr.Row():
            cam=gr.Image(sources=["webcam"],type="numpy",streaming=True,mirror_webcam=False,label="Caméra")
            live=gr.Image(type="numpy",streaming=True,label="Analyse en direct",interactive=False)
        lt=gr.Dataframe(headers=HEADERS,interactive=False,wrap=True)
        ls=gr.Textbox(label="Résultat",interactive=False)
        cam.stream(live_run,[cam,pc,cc],[live,lt,ls],stream_every=.7,time_limit=60,concurrency_id="inference",concurrency_limit=1)
    gr.Markdown("Les résultats incertains doivent être vérifiés. Un format plausible n'est pas une preuve de transcription correcte. Médias autorisés uniquement.")
if __name__=="__main__":demo.queue().launch(server_name="127.0.0.1",share=False,inbrowser=True)
