import numpy as np, json, os
from PIL import Image, ImageDraw, ImageFont
R="/home/hatch/workspace/esetu-assessment"; REPO=R+"/repos/gole-ml-genai-people-write-handwriting-dataset"
hw=np.load(R+"/data/handwriting_synth.npz"); un=np.load(R+"/data/handwriting_synth_unseen031_035.npz")
X=np.concatenate([hw["X"],un["X"]]); y=np.concatenate([hw["y"],un["y"]]); p=np.concatenate([hw["profile"],un["profile"]])
vw=json.load(open(R+"/results/q3_virtual_writers.json"))
desc={d["profile_id"]:d["style_descriptor"] for d in vw["profiles_SYN001_030"]}
desc.update({d["profile_id"]:d["archetype"] for d in vw["unseen_profiles_SYN031_035"]})
try: font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",22); small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
except: font=small=ImageFont.load_default()
def glyph(i,size=72):
    a=((1-X[i,:,:,0])*255).astype(np.uint8)
    return Image.fromarray(a).resize((size,size),Image.NEAREST)
for pi in range(35):
    pid=f"SYN{pi+1:03d}"
    sheet=Image.new("RGB",(10*76+8,10*92+70),"white"); d=ImageDraw.Draw(sheet)
    d.text((8,6),f"{pid} virtual writer (synthetic, NOT human)",fill=(18,53,91),font=font)
    d.text((8,36),desc[pid][:95],fill=(15,118,110),font=small)
    for pair in range(100):
        i=np.where((p==pi)&(y==pair))[0][0]
        x=8+(pair%10)*76; yy=64+(pair//10)*92
        sheet.paste(glyph(i),(x,yy)); d.text((x+24,yy+73),f"{pair:02d}",fill=(0,0,0),font=small)
    for out in (R+"/results/virtual_writers",REPO+"/results/virtual_writers"):
        os.makedirs(out,exist_ok=True); sheet.save(f"{out}/{pid}_contact_sheet.png")
    print(pid)
# gallery 35 rows x 8 pairs
pairs=[1,11,26,37,44,55,68,91]
W=150+8*80; H=70+35*80
g=Image.new("RGB",(W,H),"white"); d=ImageDraw.Draw(g)
d.text((8,6),"Virtual-writer gallery - 35 synthetic profiles (SYN031-035 unseen)",fill=(18,53,91),font=font)
d.text((8,36),"NOT human volunteers; genuine writers = 0",fill=(15,118,110),font=small)
for c,pair in enumerate(pairs): d.text((150+c*80+22,52),f"{pair:02d}",fill=(0,0,0),font=small)
for pi in range(35):
    yy=70+pi*80
    d.text((8,yy+28),("UNSEEN " if pi>=30 else "")+f"SYN{pi+1:03d}",fill=(18,53,91),font=small)
    for c,pair in enumerate(pairs):
        i=np.where((p==pi)&(y==pair))[0][0]
        g.paste(glyph(i,76),(150+c*80,yy))
for out in (R+"/results",REPO+"/results"): g.save(out+"/q3_virtual_writer_gallery.png")
print("gallery done")
