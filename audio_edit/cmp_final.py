import json, os, subprocess, tempfile
from pathlib import Path
import librosa, numpy as np, soundfile as sf

D = Path("/data/nfs/xiaoyu/audio_edit/test_audio/pairs_20261025")
OUT = Path("/data/nfs/xiaoyu/audio_edit/test_output/test_pairs_20261025")
SR = 24000
T = ["20261024_211650", "20261024_211734"]

def dec(p, sr=SR):
    t = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg","-y","-v","error","-i",str(p),"-vn","-ac","1",
                    "-ar",str(sr),"-c:a","pcm_s16le",t], check=True)
    y,_ = sf.read(t, dtype="float32"); os.unlink(t); return y.astype(np.float32)

def semi(y, sr=SR):
    f = librosa.pyin(y, fmin=60, fmax=1200, sr=sr, frame_length=2048,
                     hop_length=sr//100)[0]
    s = 12*np.log2(np.maximum(f,1e-9)/440.0); s[~np.isfinite(f)] = np.nan
    return s

def st(a,b):
    n=min(len(a),len(b)); a,b=a[:n],b[:n]
    m=np.isfinite(a)&np.isfinite(b)
    if m.sum()<200: return None
    d=b[m]-a[m]; off=float(np.median(d)); r=d-off
    return {"off":round(off,2),"iqr":round(float(np.percentile(r,75)-np.percentile(r,25)),2),
            "frac2":round(float((np.abs(r)<=2).mean()),3),
            "corr":round(float(np.corrcoef(a[m],b[m])[0,1]),3)}

res={}
for s in T:
    su=semi(dec(D/f"{s}.m4a"))
    srk=semi(dec(D/f"{s}__refwarp_key.wav"))
    variants={"aligned2":OUT/f"{s}.aligned2.wav","warped":OUT/f"{s}.warped.wav",
              "warped_key":OUT/f"{s}.warped_key.wav","e2e":OUT/f"{s}.e2e.wav"}
    res[s]={"input_user_vs_ref":st(su,srk)}
    for k,p in variants.items():
        res[s][k]=st(su,semi(dec(p))) | {"vs_ref":st(srk,semi(dec(p)))}
    print(f"== {s}")
    print(f"  输入 user vs ref(同调): {res[s]['input_user_vs_ref']}")
    for k in variants:
        v=res[s][k]
        print(f"  {k:11s}: vs_user corr={v['corr']:+.3f} IQR={v['iqr']:5.2f} ±2st={v['frac2']*100:3.0f}%"
              f" | vs_ref corr={v['vs_ref']['corr']:+.3f} IQR={v['vs_ref']['iqr']:5.2f}")
(OUT/"cmp_final.json").write_text(json.dumps(res,ensure_ascii=False,indent=2))
print("完成")
