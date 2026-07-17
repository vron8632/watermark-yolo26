#!/usr/bin/env python3
"""MMM 2027: Complete experiment suite — 4 datasets"""
import sys, os, time, json, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from tqdm import tqdm
from dct_watermark import embed_watermark, extract_watermark, bit_accuracy

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = '/media/oyp/数据/Projects/042_image_forensic/DuetGuard/data'
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

def fmt(s):
    h=int(s//3600); m=int((s%3600)//60); sec=int(s%60); return f'{h:02d}:{m:02d}:{sec:02d}'
def psnr(a,b):
    mse = np.mean((a.astype(np.float32)-b.astype(np.float32))**2)
    return 20*np.log10(255/(np.sqrt(mse)+1e-8))
def collect(dir, max_n=500):
    if not os.path.isdir(dir): return []
    return sorted([os.path.join(dir,f) for f in os.listdir(dir) if f.lower().endswith(('.jpg','.jpeg','.png'))])[:max_n]

def main():
    print('='*55, flush=True)
    print('  Watermark-YOLO26: MMM 2027 Full Suite', flush=True)
    print('='*55, flush=True)
    global_t0 = time.time()
    R = {}

    # ===== E1: Uniform embedding on COCO =====
    print('\n--- E1: Uniform Embedding (COCO 200) ---', flush=True)
    imgs = collect(f'{D}/coco/val2017', 200)
    accs = []
    for p in tqdm(imgs, desc='Uniform'):
        img = np.array(Image.open(p).convert('RGB'))
        msg = np.random.randint(0, 2, 64)
        wm = embed_watermark(img, msg)
        me = extract_watermark(wm)
        accs.append(bit_accuracy(msg, me))
    R['uniform_coco'] = round(np.mean(accs)*100, 1)
    print(f'  COCO: {R["uniform_coco"]}%', flush=True)

    # ===== E2: Cross-dataset =====
    print('\n--- E2: Cross-Dataset ---', flush=True)
    ds_config = [
        ('CASIA_good', f'{D}/casia2/CASIA2.0_revised/Au', 200),
        ('CASIA_bad',  f'{D}/casia2/CASIA2.0_revised/Tp', 200),
        ('AIGC_auth',  f'{D}/aigc_test/authentic', 200),
        ('AIGC_forg',  f'{D}/aigc_test/forgery', 200),
        ('Columbia',   f'{D}/columbia/ImSpliceDataset', None),
    ]
    for name, path, n in ds_config:
        paths = collect(path, n) if n else collect(path)
        if not paths: continue
        accs = []
        for p in tqdm(paths[:200], desc=name):
            img = np.array(Image.open(p).convert('RGB'))
            msg = np.random.randint(0, 2, 64)
            h, w = img.shape[:2]; h-=h%8; w-=w%8
            if h < 64 or w < 64: continue
            wm = embed_watermark(img, msg)
            me = extract_watermark(wm)
            accs.append(bit_accuracy(msg, me))
        if accs:
            R[f'cross_{name}'] = round(np.mean(accs)*100, 1)
            print(f'  {name}: {R[f"cross_{name}"]}% ({len(accs)} imgs)', flush=True)

    # ===== E3: PSNR =====
    print('\n--- E3: PSNR ---', flush=True)
    psnrs = []
    for p in tqdm(collect(f'{D}/coco/val2017', 50), desc='PSNR'):
        img = np.array(Image.open(p).convert('RGB'))
        msg = np.random.randint(0, 2, 64)
        wm = embed_watermark(img, msg)
        psnrs.append(psnr(img, wm))
    R['psnr_db'] = round(float(np.mean(psnrs)), 1)
    print(f'  PSNR: {R["psnr_db"]} dB', flush=True)

    # ===== E4: JPEG Robustness =====
    print('\n--- E4: JPEG Robustness ---', flush=True)
    for q in [95, 75, 50]:
        accs = []
        for p in tqdm(collect(f'{D}/coco/val2017', 100), desc=f'JPEG {q}'):
            img = np.array(Image.open(p).convert('RGB'))
            msg = np.random.randint(0, 2, 64)
            wm = embed_watermark(img, msg)
            buf = io.BytesIO()
            Image.fromarray(wm).save(buf, format='JPEG', quality=q)
            buf.seek(0)
            wm_jpeg = np.array(Image.open(buf).convert('RGB'))
            me = extract_watermark(wm_jpeg)
            accs.append(bit_accuracy(msg, me))
        R[f'jpeg_{q}'] = round(np.mean(accs)*100, 1)
        print(f'  JPEG q={q}: {R[f"jpeg_{q}"]}%', flush=True)

    # ===== E5: Noise Robustness =====
    print('\n--- E5: Noise Robustness ---', flush=True)
    for s in [0.01, 0.02, 0.05]:
        accs = []
        for p in tqdm(collect(f'{D}/coco/val2017', 100), desc=f'Noise {s}'):
            img = np.array(Image.open(p).convert('RGB'))
            msg = np.random.randint(0, 2, 64)
            wm = embed_watermark(img, msg)
            wn = np.clip(wm+np.random.randn(*wm.shape)*s*255, 0, 255).astype(np.uint8)
            me = extract_watermark(wn)
            accs.append(bit_accuracy(msg, me))
        R[f'noise_{s}'] = round(np.mean(accs)*100, 1)
        print(f'  Noise σ={s}: {R[f"noise_{s}"]}%', flush=True)

    # ===== E6: Delta sweep =====
    print('\n--- E6: Delta Sweep ---', flush=True)
    imgs50 = collect(f'{D}/coco/val2017', 50)
    for d in [10, 15, 20, 25, 30]:
        accs = []; ps = []
        for p in tqdm(imgs50, desc=f'Delta {d}'):
            img = np.array(Image.open(p).convert('RGB'))
            msg = np.random.randint(0, 2, 64)
            wm = embed_watermark(img, msg, delta=d)
            me = extract_watermark(wm, delta=d)
            accs.append(bit_accuracy(msg, me))
            ps.append(psnr(img, wm))
        R[f'delta_{d}'] = {'ba': round(np.mean(accs)*100, 1), 'psnr': round(float(np.mean(ps)), 1)}
        print(f'  delta={d}: BA={R[f"delta_{d}"]["ba"]}% PSNR={R[f"delta_{d}"]["psnr"]}dB', flush=True)

    # ===== Save =====
    R['total_time_s'] = round(time.time()-global_t0, 1)
    out = os.path.join(RESULTS_DIR, 'mmm_results.json')
    with open(out, 'w') as f:
        json.dump(R, f, indent=2, default=lambda x: float(x) if hasattr(x,'item') else x)
    print(f'\n✅ {out}', flush=True)
    print(f'⏱ {fmt(time.time()-global_t0)}', flush=True)

    print(f'\n{"="*55}')
    print('  Summary')
    print(f'{"="*55}')
    for k, v in R.items():
        if k == 'total_time_s': continue
        if isinstance(v, dict):
            print(f'  {k}: {v}')
        else:
            print(f'  {k}: {v}')

if __name__ == '__main__': main()
