import os
import traceback
from multiprocessing import Queue

import librosa
import soundfile
import pyloudnorm as pyln
import asyncio
import uuid
from multiprocessing import Process, Queue
import logging
import time

from utils import loudness_match_ola_lufs

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

auto_dtw_config = {
    "contact": {
        "max_do_vec_match_avg_cost": 0.4,
        "max_do_render_avg_cost": 0.28,
        # "max_do_render_avg_cost": 0.76,
    },
    "whisper": {
        "max_do_vec_match_avg_cost": 0.4,
        "max_do_render_avg_cost": 0.28,
        # "max_do_render_avg_cost": 0.76,
    },
    "hubert": {
        "max_do_vec_match_avg_cost": 0.4,
        "max_do_render_avg_cost": 0.28,
        # "max_do_render_avg_cost": 0.76,
    },
}

class WorkerWrapper:
    def __init__(self, worker_id, gpu_id):
        self.task_queue = Queue()
        self.process = Process(
            target=worker_main,
            args=(worker_id, gpu_id, self.task_queue, None),  # result_queue 后面统一
        )
        self.busy = False


class WorkerPool:
    def __init__(self, gpu_ids):
        self.task_queue = Queue()
        self.result_queue = Queue()
        self.workers = []
        self.pending = {}  # request_id -> Future
        self._listener_task = None

        for i, gpu_id in enumerate(gpu_ids):
            p = Process(
                target=worker_main,
                args=(i, gpu_id, self.task_queue, self.result_queue),
            )
            p.start()

            self.workers.append({
                "id": i,
                "gpu": gpu_id,
                "process": p,
                "busy": False
            })


    async def _result_listener(self):
        loop = asyncio.get_running_loop()
        while True:
            result = await loop.run_in_executor(
                None, self.result_queue.get
            )

            request_id = result["id"]

            future = self.pending.pop(request_id, None)
            if future:
                future.set_result(result)

            # 标记 worker 空闲
            # 简化处理：直接标记所有 worker 可能空闲
            for w in self.workers:
                w["busy"] = False

    def _ensure_listener(self):
        if self._listener_task is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            self._listener_task = asyncio.create_task(self._result_listener())

    def shutdown(self):
        for w in self.workers:
            try:
                w["process"].terminate()
            except Exception:
                pass
        for w in self.workers:
            try:
                w["process"].join(timeout=5)
            except Exception:
                pass
        if self._listener_task is not None:
            self._listener_task.cancel()

    async def submit(self, task_data):
        self._ensure_listener()
        # 等待空闲 worker
        while True:
            for w in self.workers:
                if not w["busy"]:
                    w["busy"] = True
                    break
            else:
                await asyncio.sleep(0.1)
                continue
            break

        request_id = str(uuid.uuid4())
        task_data["id"] = request_id

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self.pending[request_id] = future

        self.task_queue.put(task_data)

        result = await future
        return result

def worker_main(
    worker_id: int,
    gpu_id: int,
    task_queue: Queue,
    result_queue: Queue,
):
    # 仅在启用 CUDA 且指定了 GPU 时绑定 GPU
    if gpu_id >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # 延后导入 Torch 和 Processor，确保 CUDA_VISIBLE_DEVICES 先生效
    import torch
    from f0_replace_pipeline import render, Processor, Pipeline

    # 自动选择设备：有 CUDA 用 CUDA，否则用 CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        print(f"[Worker {worker_id}] bind to GPU {gpu_id}")
    else:
        print(f"[Worker {worker_id}] using CPU")

    # 每个进程只初始化一次 Processor
    processor = Processor(device=device)

    while True:
        task = task_queue.get()

        if task is None:
            break  # 退出信号
        logger.info(f"worker {worker_id} get task {task}")

        request_id = task["id"]

        try:
            processor.f0_method = task.get("f0_method", "crepe")
            if not task.get("samoye_only", False):
                logger.info("do f0_replace")

                detection_pitch_shift = 0

                process_time = {}

                start = time.perf_counter()
                pipeline = Pipeline(
                    ref_wave_path=task["ref_wave_path"],
                    ori_wave_path=task["wav_wave_path"],
                    processor=processor,)
                pipeline.vecmatch_debug_probe = task.get("vecmatch_debug_probe", [])
                process_time["init"] = time.perf_counter() - start

                if task.get("time_shift") in ["seg", "all"]:
                    start = time.perf_counter()
                    pipeline.get_ori_f0()
                    pipeline.get_ref_f0()
                    process_time["compute_f0_for_time_shift"] = time.perf_counter() - start
                    
                    logger.info(f"do time shift with {task['time_shift']}")
                    start = time.perf_counter()
                    pipeline.time_shift(task["time_shift"]=="seg")
                    process_time["time_shift"] = time.perf_counter() - start

                dtw_status = False
                dtw_results = None
                render_results = None
                max_do_f0_match_avg_cost = 1
                max_do_render_avg_cost = 1
                use_ref_features = task.get("use_ref_features", True)
                if task.get("dtw_match") in ["whisper", "hubert", "mix", "contact"]:
                    start = time.perf_counter()
                    sentences = task.get("sentences")
                    max_do_f0_match_avg_cost = float(task.get("max_do_vec_match_avg_cost", auto_dtw_config.get(task.get("dtw_match", "contact"), {}).get("max_do_vec_match_avg_cost", 1)))
                    
                    if not isinstance(sentences, list):
                        sentences = None
                    else:
                        sentences = [[float(item[0]), float(item[1])] for item in sentences]
                    logger.info(f"do vec match with {task.get('dtw_match', 'contact')}")
                    if task.get("force_dtw", False):
                        avg_cost, dtw_results = pipeline.full_vec_match(task.get("dtw_match", "contact"), sentences=sentences, apply_to_ref=not use_ref_features)
                        dtw_status = True
                    else:
                        try:
                            avg_cost, dtw_results = pipeline.full_vec_match(task.get("dtw_match", "contact"), sentences=sentences, apply_to_ref=not use_ref_features)
                            dtw_status = True
                        except Exception as e:
                            logger.error(f"Error in do_vec_match: {e}")
                            traceback.print_exc()
                            dtw_status = False
                    process_time["vec_match"] = time.perf_counter() - start

                max_do_render_avg_cost = float(task.get("max_do_render_avg_cost", auto_dtw_config.get(task.get("dtw_match", "contact"), {}).get("max_do_render_avg_cost", 1)))
                if task.get("f0_compare") in ["L1", "mean", "median", "kmeans"]:
                    logger.info(f"compare f0 with {task['f0_compare']}")
                    start = time.perf_counter()
                    detection_pitch_shift = pipeline.match_f0(method=task["f0_compare"], available_note_ratio=task.get("available_note_ratio", 0.8), force_octave=task.get("force_octave", True))
                    pipeline.apply_f0_delta_to_ref(detection_pitch_shift)
                    process_time["f0_compare"] = time.perf_counter() - start

                start = time.perf_counter()
                speaker_timestamps = task.get("speaker_timestamps")
                per_speaker_timbre = task.get("per_speaker_timbre", False)
                ref_audio_speaker_timestamps = task.get("ref_audio_speaker_timestamps")
                if isinstance(task["out_wave_path"], list):
                    shifts = task.get("shift")
                    if isinstance(shifts, list) and len(shifts) == len(task["out_wave_path"]):
                        outputs = []
                        for out_path, shift in zip(task["out_wave_path"], shifts):
                            outputs.append((out_path, int(shift)))
                        render_results = pipeline.render_multi_shift(
                            output=outputs,
                            spk_wave_path=task.get("spk_wave_path"),
                            sentences=dtw_results,
                            max_do_render_avg_cost=max_do_render_avg_cost,
                            detection_pitch_shift=detection_pitch_shift,
                            check_f0=task.get("check_f0", False),
                            speaker_timestamps=speaker_timestamps,
                            per_speaker_timbre=per_speaker_timbre,
                            ref_audio_speaker_timestamps=ref_audio_speaker_timestamps,
                            use_ref_features=use_ref_features)
                    else:
                        raise ValueError("shift should be a list with the same length as out_wave_path when out_wave_path is a list")
                else:
                    render_results = pipeline.render(
                        output_path=task["out_wave_path"],
                        spk_wave_path=task.get("spk_wave_path"),
                        shift=int(task.get("shift", 0)),
                        sentences=dtw_results,
                        max_do_render_avg_cost=max_do_render_avg_cost,
                        detection_pitch_shift=detection_pitch_shift,
                        check_f0=task.get("check_f0", False),
                        speaker_timestamps=speaker_timestamps,
                        per_speaker_timbre=per_speaker_timbre,
                        ref_audio_speaker_timestamps=ref_audio_speaker_timestamps,
                        use_ref_features=use_ref_features)
                process_time["render"] = time.perf_counter() - start

                result_json = {
                    "id": request_id,
                    "status": "ok",
                    "detection_pitch_shift_octave": detection_pitch_shift,
                    "detection_pitch_shift": detection_pitch_shift*12,
                    "f0_max": pipeline.f0_max,
                    "f0_min": pipeline.f0_min,
                    "f0_mean": pipeline.f0_mean,
                    "f0_std": pipeline.f0_std,
                    "f0_median": pipeline.f0_median,
                    "f0_method": processor.f0_method,
                    "dtw_status": dtw_status,
                    "dtw_results": dtw_results,
                    "dtw_avg_cost": avg_cost if dtw_status else None,
                    "render_results": render_results,
                    "max_do_f0_match_avg_cost": max_do_f0_match_avg_cost,
                    "max_do_render_avg_cost": max_do_render_avg_cost,
                    "ref_duration": len(pipeline.get_audio_ref()) / pipeline.sample_rate,
                    "ori_duration": len(pipeline.get_audio_ori()) / pipeline.sample_rate,
                    "process_time": process_time
                }
                if pipeline.vecmatch_debug_probe_result is not None and len(pipeline.vecmatch_debug_probe_result) > 0:
                    result_json["vecmatch_debug_probe_result"] = pipeline.vecmatch_debug_probe_result
                logger.info(f"worker {worker_id} result json {result_json}")
                result_queue.put(result_json)
            else:
                logger.info("do samoye")
                audio, sr = librosa.load(task["wav_wave_path"], mono=True, sr=16000)
                meter = pyln.Meter(sr)  # ITU-R BS.1770
                # 先归一化到-15 LUFS
                loudness = meter.integrated_loudness(audio)
                audio = pyln.normalize.loudness(audio, loudness, -15.0)
                pit = processor.compute_f0_with_time(audio, sr)
                ppg = processor.compute_whisper(audio, sr)
                vec = processor.compute_hubert(audio, sr)
                if isinstance(task["out_wave_path"], list):
                    shifts = task.get("shift")
                    if isinstance(shifts, list) and len(shifts) == len(task["out_wave_path"]):
                        outputs = []
                        for out_path, shift in zip(task["out_wave_path"], shifts):
                            res = processor.generate(
                                ppg = ppg,
                                pit = pit,
                                vec = vec,
                                shift=int(shift),
                                spk = task["ref_wave_path"]
                            )
                            res_sr = processor.samoye_config.data.sampling_rate
                            
                            audio_resample= librosa.resample(audio, orig_sr=sr, target_sr=res_sr)
                            res = loudness_match_ola_lufs(res, audio_resample, res_sr)
                            meter = pyln.Meter(res_sr)
                            loudness = meter.integrated_loudness(res)
                            res = pyln.normalize.loudness(res, loudness, -14.0)

                            soundfile.write(out_path, res, res_sr)
                    else:
                        raise ValueError("shift should be a list with the same length as out_wave_path when out_wave_path is a list")
                else:
                    res = processor.generate(
                        ppg = ppg,
                        pit = pit,
                        vec = vec,
                        shift=task.get("shift", 0),
                        spk = task["ref_wave_path"]
                    )
                    res_sr = processor.samoye_config.data.sampling_rate
                    soundfile.write(task["out_wave_path"], res, res_sr)
                result_queue.put({
                    "id": request_id,
                    "status": "ok",
                })

        except Exception as e:
            result_queue.put({
                "id": request_id,
                "status": "error",
                "error": traceback.format_exc()
            })