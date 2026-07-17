#!/usr/bin/env python3
"""MMM 2027 Experiment Suite"""
import sys, os, time, json, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from tqdm import tqdm
from dct_watermark import embed_watermark, extract_watermark, bit_accuracy

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_DIR = '/media/oyp/数据/Projects/042_image_forensic/DuetGuard/data/coco/val2017'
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
    print('='*50, flush=True)
    print('  Watermark-YOLO26: MMM 2027', flush=True)
    print('='*50, flush=True)
    t0 = time.time(); results = {}
    imgs = collect(VAL_DIR, 200)
    print(f'  Images: {len(imgs)}\n', flush=True)

    # E1: Uniform
    print('--- E1: Uniform Embedding ---', flush=True)
    accs = []
    for p in tqdm(imgs, desc='Uniform'):
        img = np.array(Image.open(p).convert('RGB'))
        msg = np.random.randint(0, 2, 64)
        wm = embed_watermark(img, msg)
        me = extract_watermark(wm)
        accs.append(bit_accuracy(msg, me))
    ba = np.mean(accs)*100
    results['uniform'] = round(ba, 1)
    print(f'  Bit Accuracy: {ba:.1f}%\n', flush=True)

    # E2: JPEG
    print('--- E2: JPEG Robustness ---', flush=True)
    for q in [95, 75, 50]:
        accs = []
        for p in tqdm(imgs[:100], desc=f'JPEG {q}'):
            img = np.array(Image.open(p).convert('RGB'))
            msg = np.random.randint(0, 2, 64)
            wm = embed_watermark(img, msg)
            buf = io.BytesIO()
            Image.fromarray(wm).save(buf, format='JPEG', quality=q)
            buf.seek(0)
            wm_jpeg = np.array(Image.open(buf).convert('RGB'))
            me = extract_watermark(wm_jpeg)
            accs.append(bit_accuracy(msg, me))
        a = np.mean(accs)*100
        results[f'jpeg_{q}'] = round(a, 1)
        print(f'  JPEG q={q}: {a:.1f}%', flush=True)
    print(flush=True)

    # E3: Gaussian noise
    print('--- E3: Gaussian Noise ---', flush=True)
    for s in [0.01, 0.05]:
        accs = []
        for p in tqdm(imgs[:100], desc=f'Noise {s}'):
            img = np.array(Image.open(p).convert('RGB'))
            msg = np.random.randint(0, 2, 64)
            wm = embed_watermark(img, msg)
            wn = np.clip(wm+np.random.randn(*wm.shape)*s*255, 0, 255).astype(np.uint8)
            me = extract_watermark(wn)
            accs.append(bit_accuracy(msg, me))
        a = np.mean(accs)*100
        results[f'noise_{s}'] = round(a, 1)
        print(f'  Noise σ={s}: {a:.1f}%', flush=True)
    print(flush=True)

    # E4: Capacity
    print('--- E4: Capacity ---', flush=True)
    for ml in [32, 64, 128, 256]:
        accs = []
        for p in tqdm(imgs[:50], desc=f'Cap {ml}'):
            img = np.array(Image.open(p).convert('RGB'))
            msg = np.random.randint(0, 2, ml)
            wm = embed_watermark(img, msg)
            me = extract_watermark(wm, msg_len=ml)
            accs.append(bit_accuracy(msg, me))
        a = np.mean(accs)*100
        results[f'capacity_{ml}'] = round(a, 1)
        print(f'  {ml} bits: {a:.1f}%', flush=True)
    print(flush=True)

    # E5: PSNR
    print('--- E5: PSNR ---', flush=True)
    psnrs = []
    for p in tqdm(imgs[:50], desc='PSNR'):
        img = np.array(Image.open(p).convert('RGB'))
        msg = np.random.randint(0, 2, 64)
        wm = embed_watermark(img, msg)
        psnrs.append(psnr(img, wm))
    results['psnr_db'] = round(float(np.mean(psnrs)), 1)
    print(f'  PSNR: {results["psnr_db"]:.1f} dB\n', flush=True)

    # Save
    out = os.path.join(RESULTS_DIR, 'mmm_results.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'✅ {out}', flush=True)
    print(f'⏱ {fmt(time.time()-t0)}', flush=True)

    # Summary
    print(f'\n{"="*50}')
    print('  Summary')
    print(f'{"="*50}')
    for k,v in results.items():
        print(f'  {k}: {v}')

if __name__ == '__main__': main()
