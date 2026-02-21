import f0_replace_pipeline
import pyloudnorm as pyln
import librosa
import soundfile
import multiprocessing
import os
import torch
import traceback

def process_worker(args):
    song_id_list, device = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    print("process worker:", device, len(song_id_list))
    processor = f0_replace_pipeline.Processor()
    for song_id in song_id_list:
        process_song_all_tonal(song_id, processor)

def process_song_all_tonal(song_id, processor):
    audio_path = f"/data/nfs/separate/vocal/{song_id}-干声.mp3";

    audio = None
    sr = None
    pit = None
    ppg = None
    vec = None

    for shift in range(-12, 13):
        out_path = f"/data/code/PythonProjects/DiffPitcher/outputs/separate-vocal/render/{song_id}/{song_id}_vocal_{shift}.mp3"
        if os.path.exists(out_path):
            continue
        print("process:", song_id, shift)
        try:
            if audio is None:
                audio, sr = librosa.load(audio_path, mono=True, sr=16000)
                meter = pyln.Meter(sr)  # ITU-R BS.1770
                # 先归一化到-15 LUFS
                loudness = meter.integrated_loudness(audio)
                audio = pyln.normalize.loudness(audio, loudness, -15.0)
            if pit is None:
                pit = processor.compute_f0_with_time(audio, sr)
            if ppg is None:
                ppg = processor.compute_whisper(audio, sr)
            if vec is None:
                vec = processor.compute_hubert(audio, sr)
            res = processor.generate(
                ppg = ppg,
                pit = pit,
                vec = vec,
                shift=shift,
                spk = audio_path
            )
            res_sr = processor.samoye_config.data.sampling_rate
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            soundfile.write(out_path, res, res_sr)
            print(f"processed {song_id} {shift}: {out_path}")
        except Exception as e:
            print(f"Error processing {song_id} {shift}: {e}")
            traceback.print_exc()

def get_song_ids():
    # list /data/nfs/separate/vocal/
    for file in os.listdir("/data/nfs/separate/vocal/"):
        if file.endswith(".mp3"):
            yield int(file.split("-")[0])

if __name__ == "__main__":
    num_worker = 1
    process_lists = [[] for _ in range(num_worker)]
    count = 0
    for songid in get_song_ids():
        # print("process songid:", songid)
        # process_song_all_tonal(songid)
        # print(songid)
        process_lists[count % num_worker].append(songid)
        count += 1
    pool = multiprocessing.Pool(num_worker)
    pool.map(process_worker, [(process_lists[i], i) for i in range(num_worker)])