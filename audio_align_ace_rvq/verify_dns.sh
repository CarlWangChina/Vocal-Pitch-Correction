#!/bin/bash
# 等 fetch_dns_tail.sh 拼完, 再对照 /tmp/dns_files.txt 校验 90 个 parquet, 并抽检采样率。
D=/home/w-4090/projects/audio_edit/data/DNS-Noise
F=$D/noise/data_000036.parquet
SIZE=424963996
echo "等待拼装完成...  $(date +%H:%M:%S)"
while true; do
  n=$(stat -c %s "$F" 2>/dev/null || echo 0)
  [ "$n" = "$SIZE" ] && break
  grep -q 'STILL SHORT' /tmp/fetch_dns_tail.log 2>/dev/null && { echo "拼装失败, 放弃"; break; }
  ps aux | grep -q '[f]etch_dns_tail.sh' || { echo "下载脚本已退出但文件是 $n/$SIZE"; break; }
  sleep 60
done
echo "==== 清单校验 $(date +%H:%M:%S)"
/usr/bin/python3 - <<'PY'
import os, collections
D='/home/w-4090/projects/audio_edit/data/DNS-Noise'
bad=[]; tot=0; cnt=collections.Counter(); n_ok=0
for ln in open('/tmp/dns_files.txt'):
    ln=ln.strip()
    if not ln or ln.startswith('#'): continue
    p,s=ln.split(); s=int(s)
    split=p.split('/')[0]; cnt[split]+=1
    f=os.path.join(D,p)
    c=os.path.getsize(f) if os.path.exists(f) else 0
    if c==s: n_ok+=1; tot+=s
    else: bad.append((p,c,s))
print(f'完整 {n_ok} / 应有 {sum(cnt.values())}  ({dict(cnt)})')
print(f'总计 {tot/1e9:.2f} GB')
print('不完整:' if bad else '全部字节数与清单一致')
for p,c,s in bad: print(f'  {p}  {c}/{s}')
PY
echo "==== 抽检(acestep env: soundfile)"
/home/w-4090/miniconda3/envs/acestep/bin/python - <<'PY'
import glob, soundfile as sf
for pat in ('noise', 'rir', 'mic_ir'):
    fs=sorted(glob.glob(f'/home/w-4090/projects/audio_edit/data/DNS-Noise/{pat}/*.parquet'))
    if not fs: print(pat, '无文件'); continue
    f=fs[0]
    try:
        info=sf.info(f)
        print(f'{pat}: {len(fs)} 个文件; 抽检 {f.split("/")[-1]} -> {info.samplerate} Hz, '
              f'{info.channels}ch, {info.frames} 帧 = {info.frames/info.samplerate:.2f}s, {info.format}')
    except Exception as e:
        print(f'{pat}: 抽检失败 {type(e).__name__}: {e}')
PY
echo "==== 完成 $(date +%H:%M:%S)"
