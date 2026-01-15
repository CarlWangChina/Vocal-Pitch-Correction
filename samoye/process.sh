# rm tmp/*
# python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/如愿跑调版-男声wzh_100hzfilter.wav --wave data/如愿跑调版-男声wzh_100hzfilter_fixpitch.wav --out data/outputs --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0

# rm tmp/*
# python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/input/如愿走掉少_100hzfilter.wav --wave data/input/如愿走掉少_100hzfilter_fixpitch.wav --out data/outputs --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0
# rm tmp/*
# python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/input/如愿走调中_100hzfilter.wav --wave data/input/如愿走调中_100hzfilter_fixpitch.wav --out data/outputs --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0
# rm tmp/*
# python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/input/如愿走调多_100hzfilter.wav --wave data/input/如愿走调多_100hzfilter_fixpitch.wav --out data/outputs --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0
# rm tmp/*

# rm tmp/*
# python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/如愿跑调版-男声wzh_100hzfilter.wav --wave data/如愿跑调版-男声wzh_100hzfilter_fixpitch.wav --out data/outputs --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0
rm tmp/*
python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/input/如愿走掉少_100hzfilter.wav --wave data/diffpitch前后10秒交替/如愿走掉少.wav --out data/diffpitch前后交替混合再进入samoye --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0
rm tmp/*
python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/input/如愿走调中_100hzfilter.wav --wave data/diffpitch前后10秒交替/如愿走调中.wav --out data/diffpitch前后交替混合再进入samoye --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0
rm tmp/*
python svc_inference.py --config configs/sovits_spk_1700h.yaml --model sovits_spk_1700h_0020.pt --spk data/input/如愿走调多_100hzfilter.wav --wave data/diffpitch前后10秒交替/如愿走调多.wav --out data/diffpitch前后交替混合再进入samoye --ppg tmp/ry.ppg.npy --vec tmp/ry.vec.npy --pit tmp/ry.plt.npy --shift 0
rm tmp/*
