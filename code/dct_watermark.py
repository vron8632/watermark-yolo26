"""DCT-QIM 水印 — 修复维度问题"""
import numpy as np
import cv2

def embed_watermark(cover, message, strength_map=None, delta=15):
    H, W = cover.shape[:2]
    ycrcb = cv2.cvtColor(cover, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)
    H -= H % 8; W -= W % 8
    y = y[:H, :W]
    n_h, n_w = H // 8, W // 8
    
    if strength_map is not None:
        sm = cv2.resize(strength_map, (W, H))
    else:
        sm = np.ones((H, W))
    
    y_wm = np.zeros_like(y)
    for i in range(n_h):
        for j in range(n_w):
            bi = (i * n_w + j) % len(message)
            b = y[i*8:(i+1)*8, j*8:(j+1)*8]
            d = cv2.dct(b.astype(np.float32))
            ls = sm[i*8:(i+1)*8, j*8:(j+1)*8].mean()
            ld = delta * (0.5 + ls)
            u, v = 4, 1
            if message[bi] == 1:
                d[u, v] = np.round(d[u, v] / ld) * ld + ld / 2
            else:
                d[u, v] = np.round(d[u, v] / ld) * ld
            y_wm[i*8:(i+1)*8, j*8:(j+1)*8] = cv2.idct(d)
    
    out = ycrcb.copy()
    out[:H, :W, 0] = np.clip(y_wm, 0, 255)
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2RGB).astype(np.uint8)


def extract_watermark(watermarked, msg_len=64, delta=15):
    ycrcb = cv2.cvtColor(watermarked, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)
    H, W = y.shape[0] - y.shape[0] % 8, y.shape[1] - y.shape[1] % 8
    y = y[:H, :W]
    n_h, n_w = H // 8, W // 8
    
    votes = [[] for _ in range(msg_len)]
    for i in range(n_h):
        for j in range(n_w):
            bi = (i * n_w + j) % msg_len
            d = cv2.dct(y[i*8:(i+1)*8, j*8:(j+1)*8].astype(np.float32))
            bit = 1 if (np.round(d[4, 1] / delta) % 2 == 1) else 0
            votes[bi].append(bit)
    
    return np.array([1 if sum(v) > len(v)/2 else 0 for v in votes])


def bit_accuracy(msg1, msg2):
    return np.mean(msg1 == msg2)
