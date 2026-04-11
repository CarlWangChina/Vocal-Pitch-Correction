import os
import traceback
from multiprocessing import Queue

import librosa
import soundfile
import pyloudnorm as pyln
from f0_replace_pipeline import render, Processor, Pipeline  # 替换为你的模块路径
import asyncio
import uuid
from multiprocessing import Process, Queue
import logging
import time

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
        "max_do_render_avg_cost": 0.6,
    },
    "whisper": {
        "max_do_vec_match_avg_cost": 0.4,
        "max_do_render_avg_cost": 0.6,
    },
    "hubert": {
        "max_do_vec_match_avg_cost": 0.4,
        "max_do_render_avg_cost": 0.6,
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

        asyncio.create_task(self._result_listener())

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

    async def submit(self, task_data):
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
    # 绑定 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"[Worker {worker_id}] bind to GPU {gpu_id}")

    # 每个进程只初始化一次 Processor
    processor = Processor(device="cuda")

    while True:
        task = task_queue.get()

        if task is None:
            break  # 退出信号

        request_id = task["id"]

        try:
            processor.f0_method = task.get("f0_method", "rmvpe")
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
                if task.get("dtw_match") in ["whisper", "hubert", "mix", "contact"]:
                    start = time.perf_counter()
                    sentences = task.get("sentences")
                    max_do_f0_match_avg_cost = float(task.get("max_do_vec_match_avg_cost", auto_dtw_config.get(task["dtw_match"], {}).get("max_do_vec_match_avg_cost", 1)))
                    # if isinstance(sentences, list):
                    #     logger.info(f"do vec match with {task['dtw_match']} and sentences: {len(sentences)}")
                    #     if task.get("force_dtw", False):
                    #         dtw_results = pipeline.do_vec_match_with_sentences(
                    #             sentences,
                    #             use_vector=task["dtw_match"], 
                    #             max_do_f0_match_avg_cost=max_do_f0_match_avg_cost)
                    #         dtw_status = True
                    #     else:
                    #         try:
                    #             dtw_results = pipeline.do_vec_match_with_sentences(
                    #                 sentences, 
                    #                 use_vector=task["dtw_match"], 
                    #                 max_do_f0_match_avg_cost=max_do_f0_match_avg_cost)
                    #             dtw_status = True
                    #         except Exception as e:
                    #             logger.error(f"Error in do_vec_match: {e}")
                    #             traceback.print_exc()
                    #             dtw_status = False
                    # else:
                    #     logger.info(f"do vec match with {task['dtw_match']}")
                    #     if task.get("force_dtw", False):
                    #         avg_cost, dtw_results = pipeline.full_vec_match(task["dtw_match"])
                    #         dtw_status = True
                    #     else:
                    #         try:
                    #             avg_cost, dtw_results = pipeline.full_vec_match(task["dtw_match"])
                    #             dtw_status = True
                    #         except Exception as e:
                    #             logger.error(f"Error in do_vec_match: {e}")
                    #             traceback.print_exc()
                    #             dtw_status = False
                    
                    if not isinstance(sentences, list):
                        sentences = None
                    else:
                        sentences = [[float(item[0]), float(item[1])] for item in sentences]
                    logger.info(f"do vec match with {task['dtw_match']}")
                    if task.get("force_dtw", False):
                        avg_cost, dtw_results = pipeline.full_vec_match(task["dtw_match"], sentences=sentences)
                        dtw_status = True
                    else:
                        try:
                            avg_cost, dtw_results = pipeline.full_vec_match(task["dtw_match"], sentences=sentences)
                            dtw_status = True
                        except Exception as e:
                            logger.error(f"Error in do_vec_match: {e}")
                            traceback.print_exc()
                            dtw_status = False
                    process_time["vec_match"] = time.perf_counter() - start

                max_do_render_avg_cost = float(task.get("max_do_render_avg_cost", auto_dtw_config.get(task["dtw_match"], {}).get("max_do_render_avg_cost", 1)))
                if task.get("f0_compare") in ["L1", "mean", "median", "kmeans"]:
                    logger.info(f"compare f0 with {task['f0_compare']}")
                    start = time.perf_counter()
                    detection_pitch_shift = pipeline.match_f0(method=task["f0_compare"], available_note_ratio=task.get("available_note_ratio", 0.8))
                    pipeline.apply_f0_delta_to_ref(detection_pitch_shift)
                    process_time["f0_compare"] = time.perf_counter() - start
                
                start = time.perf_counter()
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
                            check_f0=task.get("check_f0", False))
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
                        check_f0=task.get("check_f0", False))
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