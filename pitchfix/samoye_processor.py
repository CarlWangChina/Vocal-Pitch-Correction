
import torch
import sys
import os
import logging
from omegaconf import OmegaConf
from types import SimpleNamespace
import librosa
import numpy as np

CURRENT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CURRENT_PATH)
SAMOYE_PATH = os.path.join(CURRENT_PATH, "samoye")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

import samoye.pitch.inference
import samoye.hubert.inference
import samoye.whisper_svc.inference
import samoye.svc_inference
from samoye.rmvpe.inference import RMVPE
from samoye.feature_retrieval import (
    IRetrieval,
    DummyRetrieval,
    FaissIndexRetrieval,
    load_retrieve_index,
)
import crepe  # 此时从 SAMOYE_PATH/crepe 加载本地 fork，而不是 pip 的 crepe

class Processor:
    def __init__(self, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.whisper = samoye.whisper_svc.inference.load_model(
            os.path.join(SAMOYE_PATH, "whisper_pretrain", "large-v2.pt"), device)
        
        self.hubert = samoye.hubert.inference.load_model(
            os.path.join(SAMOYE_PATH,"hubert_pretrain", "hubert-soft-0d54a1f4.pt"), device)

        self.samoye_config = OmegaConf.load(os.path.join(SAMOYE_PATH, "configs", "sovits_spk_1700h.yaml"))
        self.samoye_model = samoye.svc_inference.SynthesizerInfer(
                self.samoye_config.data.filter_length // 2 + 1, 
                self.samoye_config.data.segment_size // self.samoye_config.data.hop_length, 
                self.samoye_config
            )
        samoye.svc_inference.load_svc_model(os.path.join(SAMOYE_PATH, "vits_pretrain", "sovits_spk_1700h_0020.pt"), self.samoye_model)
        self.retrieval_config = SimpleNamespace(
            enable_retrieval = False)
        self.samoye_retrieval = samoye.svc_inference.create_retrival(self.retrieval_config)
        self.samoye_model.eval()
        self.samoye_model.to(device)
        self.rmvpe_model = RMVPE(os.path.join(SAMOYE_PATH, "rmvpe", "rmvpe.pt"))
        self.f0_method = "rmvpe"
        
    @staticmethod
    def preprocess_audio(audio, ori_sr, target_sr=16000):
        if audio.ndim == 2:
            # (N, 2) 或 (2, N)
            if audio.shape[1] == 2:
                audio = audio.mean(axis=1)
            elif audio.shape[0] == 2:
                audio = audio.mean(axis=0)
        # 音频采样率转换
        if ori_sr != target_sr:
            audio = librosa.resample(audio, orig_sr=ori_sr, target_sr=target_sr)
        return audio
    
    # 计算 whisper
    @torch.inference_mode()
    def compute_whisper(self, audio, sr, return_numpy=True):
        audio = self.preprocess_audio(audio, sr)
        audln = audio.shape[0]

        ppg_list = []
        idx_s = 0

        while (idx_s + 15 * 16000 < audln):
            short = audio[idx_s:idx_s + 15 * 16000]
            idx_s += 15 * 16000

            ppgln = 15 * 16000 // 320

            if self.device != "cpu":
                short = short.astype(np.float32)

            mel = samoye.whisper_svc.inference.log_mel_spectrogram(short).to(self.device)

            if self.device != "cpu":
                mel = mel.half()

            with torch.no_grad():
                # mel = mel + torch.randn_like(mel) * 0.1
                ppg = self.whisper.encoder(mel.unsqueeze(0))
                ppg = ppg.view(ppg.shape[1], ppg.shape[2])[:ppgln]   # 保持 tensor
                ppg_list.append(ppg)

        if idx_s < audln:
            short = audio[idx_s:audln]
            ppgln = (audln - idx_s) // 320

            if self.device != "cpu":
                short = short.astype(np.float32)

            mel = samoye.whisper_svc.inference.log_mel_spectrogram(short).to(self.device)

            if self.device != "cpu":
                mel = mel.half()

            with torch.no_grad():
                # mel = mel + torch.randn_like(mel) * 0.1
                ppg = self.whisper.encoder(mel.unsqueeze(0))
                ppg = ppg.view(ppg.shape[1], ppg.shape[2])[:ppgln]
                ppg_list.append(ppg)

        # 在 GPU 上拼接
        if len(ppg_list) == 0:
            return None

        ppg_all = torch.cat(ppg_list, dim=0)

        if return_numpy:
            return ppg_all.cpu().float().numpy()
        else:
            return ppg_all

    # 计算 hubert
    @torch.inference_mode()
    def compute_hubert(self, audio, sr, return_numpy=True):
        audio = self.preprocess_audio(audio, sr)
        audln = audio.shape[0]

        vec_list = []
        idx_s = 0

        while (idx_s + 20 * 16000 < audln):
            feats = audio[idx_s:idx_s + 20 * 16000]
            idx_s += 20 * 16000

            feats = torch.from_numpy(feats).to(self.device)
            feats = feats[None, None, :]

            if self.device != "cpu":
                feats = feats.half()

            with torch.no_grad():
                vec = self.hubert.units(feats)
                vec = vec.view(vec.shape[1], vec.shape[2])
                vec_list.append(vec)

        if idx_s < audln:
            feats = audio[idx_s:audln]
            feats = torch.from_numpy(feats).to(self.device)
            feats = feats[None, None, :]

            if self.device != "cpu":
                feats = feats.half()

            with torch.no_grad():
                vec = self.hubert.units(feats)
                vec = vec.view(vec.shape[1], vec.shape[2])
                vec_list.append(vec)

        if len(vec_list) == 0:
            return None

        vec_all = torch.cat(vec_list, dim=0)

        if return_numpy:
            return vec_all.cpu().float().numpy()
        else:
            return vec_all
    
    @staticmethod
    def fill_unvoiced(f0, max_gap=5):
        f0 = f0.copy()
        idx = np.where(f0 == 0)[0]

        if len(idx) == 0:
            return f0

        start = None
        for i in range(len(f0)):
            if f0[i] == 0 and start is None:
                start = i
            elif f0[i] != 0 and start is not None:
                if i - start <= max_gap:
                    f0[start:i] = np.interp(
                        np.arange(start, i),
                        [start - 1, i],
                        [f0[start - 1], f0[i]]
                    )
                start = None

        return f0

    @staticmethod
    def forward_fill_unvoiced(f0, max_gap=5000):
        f0 = f0.copy()
        last_val = 0
        gap_start = None

        for i in range(len(f0)):
            if f0[i] > 0:
                # 有效值
                if gap_start is not None:
                    gap_len = i - gap_start
                    if gap_len <= max_gap and last_val > 0:
                        f0[gap_start:i] = last_val
                    gap_start = None
                last_val = f0[i]

            else:
                # 遇到0
                if gap_start is None:
                    gap_start = i

        # 处理结尾的gap（重点）
        if gap_start is not None:
            gap_len = len(f0) - gap_start
            if gap_len <= max_gap and last_val > 0:
                f0[gap_start:] = last_val

        return f0

    @torch.inference_mode()
    def compute_f0(self, audio, sr):
        audio = self.preprocess_audio(audio, sr)
        audio = torch.tensor(np.copy(audio).astype(np.float32))[None]
        method = self.f0_method
        if method == "rmvpe":
            pitch_rmvpe = self.rmvpe_model.infer_from_audio(
                audio.view(-1),
                sample_rate=16000,
                thred=0.0001,
                use_viterbi=True
            )

            pitch_rmvpe = torch.nan_to_num(pitch_rmvpe, nan=0)

            # 转 numpy
            f0 = pitch_rmvpe.cpu().detach().numpy()

            # 填补短 gap
            f0 = self.forward_fill_unvoiced(f0, max_gap=5000)

            logger.info("f0 shape(rmvpe): %s max: %s min: %s", f0.shape, f0.max(), f0.min())

            return torch.tensor(f0)
        elif method == "crepe":
            # audio = audio + torch.randn_like(audio) * 0.001
            # Here we'll use a 20 millisecond hop length
            hop_length = 320
            fmin = 50
            fmax = 1000
            model = "full"
            batch_size = 512
            pitch = crepe.predict(
                audio,
                16000,
                hop_length,
                fmin,
                fmax,
                model,
                batch_size=batch_size,
                device=self.device,
                return_periodicity=False,
            )
            pitch = np.repeat(pitch, 2, -1)  # 320 -> 160 * 2
            pitch = crepe.filter.mean(pitch, 5)
            pitch = pitch.squeeze(0)
            logger.info("f0 shape(crepe): %s max: %s min: %s", pitch.shape, pitch.max(), pitch.min())

            return pitch
        else:
            raise ValueError("method must be rmvpe or crepe")
    
    @torch.inference_mode()    
    def compute_f0_with_time(self, audio, sr):
        pitch = self.compute_f0(audio, sr)
        # print(pitch.shape)
        pitch = pitch.tolist()
        res = []
        for i in range(len(pitch)):
            t = i * 10
            minute = t // 60000
            seconds = (t - minute * 60000) // 1000
            millisecond = t % 1000
            
            res.append((f"{minute}m {seconds}s {millisecond:3d}",int(pitch[i])))
        
        return res
    
    @torch.inference_mode()    
    def generate_batch(self, ppg, pit, vec, shift_list, spk):

        device = self.device

        # ====== 1. 特征直接转 tensor ======
        if not torch.is_tensor(ppg):
            ppg = torch.from_numpy(ppg)
        if not torch.is_tensor(vec):
            vec = torch.from_numpy(vec)

        ppg = ppg.to(device).float()
        vec = vec.to(device).float()

        # ====== 2. 在 GPU 上 repeat ======
        ppg = ppg.repeat_interleave(2, dim=0)
        vec = vec.repeat_interleave(2, dim=0)

        # ====== 3. pitch 批量 shift ======
        pit_local = torch.tensor([item[1] for item in pit], device=device).float()

        pitch_list = []
        for shift in shift_list:
            if shift == 0:
                pitch_list.append(pit_local)
            else:
                ratio = 2 ** (shift / 12)
                pitch_list.append(pit_local * ratio)

        pit = torch.stack(pitch_list, dim=0)

        # ====== 4. 推理 ======
        out_audio = self.svc_infer_batch(spk, pit, ppg, vec)
        return out_audio

    @torch.inference_mode()    
    def svc_infer_batch(self, spk, pit, ppg, vec):

        device = self.device

        with torch.no_grad():

            # =========================
            # 1. 长度对齐
            # =========================
            len_min = min(pit.size(1), vec.size(0), ppg.size(0))

            pit = pit[:, :len_min].to(device)
            vec = vec[:len_min].to(device)
            ppg = ppg[:len_min].to(device)
            spk = spk.to(device)

            batch_size = pit.size(0)

            # =========================
            # 2. retrieval 只做一次
            # =========================
            if not isinstance(self.samoye_retrieval, DummyRetrieval):

                ppg = self.samoye_retrieval.retriv_whisper(ppg)
                vec = self.samoye_retrieval.retriv_hubert(vec)

            ppg = ppg.to(device)
            vec = vec.to(device)

            # =========================
            # 3. 预计算 source（避免 chunk 重复算）
            # =========================
            source = self.samoye_model.pitch2source(pit)

            hop_size = self.samoye_config.data.hop_length

            # =========================
            # 4. 推理参数
            # =========================
            all_frame = len_min
            hop_frame = 10
            out_chunk = 2500
            out_index = 0

            # tensor 形式缓存输出（比 list.extend 快很多）
            out_audio = [[] for _ in range(batch_size)]

            # =========================
            # 5. chunk 推理
            # =========================
            while out_index < all_frame:

                if out_index == 0:
                    cut_s = 0
                    cut_s_out = 0
                else:
                    cut_s = out_index - hop_frame
                    cut_s_out = hop_frame * hop_size

                if out_index + out_chunk + hop_frame > all_frame:
                    cut_e = all_frame
                    cut_e_out = -1
                else:
                    cut_e = out_index + out_chunk + hop_frame
                    cut_e_out = -hop_frame * hop_size

                # ===== 特征切片（不再 retrieval、不再 to(device)）
                sub_ppg = ppg[cut_s:cut_e].unsqueeze(0)
                sub_vec = vec[cut_s:cut_e].unsqueeze(0)

                sub_ppg = sub_ppg.expand(batch_size, -1, -1)
                sub_vec = sub_vec.expand(batch_size, -1, -1)

                sub_pit = pit[:, cut_s:cut_e]

                sub_len = torch.LongTensor([cut_e - cut_s]).to(device)

                sub_har = source[:, :, cut_s * hop_size : cut_e * hop_size]

                # ===== 推理
                sub_out = self.samoye_model.inference(
                    sub_ppg, sub_vec, sub_pit, spk, sub_len, sub_har
                )

                # ===== 只在这里回 CPU
                sub_out = sub_out[:, 0].cpu()

                for i in range(batch_size):
                    out_audio[i].append(sub_out[i][cut_s_out:cut_e_out])

                out_index += out_chunk

            # =========================
            # 6. 最终拼接
            # =========================
            out_audio = [torch.cat(item).numpy() for item in out_audio]

        return out_audio

    @torch.inference_mode()    
    def generate(self, ppg, pit, vec, shift, spk):
        # ppg是whisper, pit是crepe, vec是hubert
        spk_wav_path = [spk]

        ppg = np.repeat(ppg, 2, 0)  # 320 PPG -> 160 * 2
        ppg = torch.FloatTensor(ppg)
        # ppg = torch.zeros_like(ppg)

        vec = np.repeat(vec, 2, 0)  # 320 PPG -> 160 * 2
        vec = torch.FloatTensor(vec)
        # vec = torch.zeros_like(vec)

        print("pitch shift: ", shift)
        pit = [item[1] for item in pit]
        if shift == 0:
            pass
        else:
            pit = np.array(pit)
            source = pit[pit > 0]
            source_ave = source.mean()
            source_min = source.min()
            source_max = source.max()
            print(
                f"source pitch statics: mean={source_ave:0.1f}, \
                    min={source_min:0.1f}, max={source_max:0.1f}"
            )
            shift = 2 ** (shift / 12)
            pit = pit * shift
        pit = torch.FloatTensor(pit)

        # out_audio = samoye.svc_inference.svc_infer(
        #     self.samoye_model, 
        #     self.samoye_retrieval, 
        #     spk_wav_path,
        #     pit,
        #     ppg,
        #     vec,
        #     self.samoye_config, 
        #     self.device)
        out_audio = self.svc_infer(spk_wav_path, pit, ppg, vec)
        return out_audio
    
    @torch.inference_mode()    
    def svc_infer(self, spk_wav_path, pit, ppg, vec):
        len_pit = pit.size()[0]
        len_vec = vec.size()[0]
        len_ppg = ppg.size()[0]
        len_min = min(len_pit, len_vec)
        len_min = min(len_min, len_ppg)
        pit = pit[:len_min]
        vec = vec[:len_min, :]
        ppg = ppg[:len_min, :]

        with torch.no_grad():
            source = pit.unsqueeze(0).to(self.device)
            source = self.samoye_model.pitch2source(source)
            pitwav = self.samoye_model.source2wav(source)
            # write("svc_out_pit.wav", hp.data.sampling_rate, pitwav)

            hop_size = self.samoye_config.data.hop_length
            all_frame = len_min
            hop_frame = 10
            out_chunk = 2500  # 25 S
            out_index = 0
            out_audio = []

            while out_index < all_frame:

                if out_index == 0:  # start frame
                    cut_s = 0
                    cut_s_out = 0
                else:
                    cut_s = out_index - hop_frame
                    cut_s_out = hop_frame * hop_size

                if out_index + out_chunk + hop_frame > all_frame:  # end frame
                    cut_e = all_frame
                    cut_e_out = -1
                else:
                    cut_e = out_index + out_chunk + hop_frame
                    cut_e_out = -1 * hop_frame * hop_size

                sub_ppg = self.samoye_retrieval.retriv_whisper(ppg[cut_s:cut_e, :])
                sub_vec = self.samoye_retrieval.retriv_hubert(vec[cut_s:cut_e, :])
                sub_ppg = sub_ppg.unsqueeze(0).to(self.device)
                sub_vec = sub_vec.unsqueeze(0).to(self.device)
                sub_pit = pit[cut_s:cut_e].unsqueeze(0).to(self.device)
                sub_len = torch.LongTensor([cut_e - cut_s]).to(self.device)
                sub_har = source[:, :, cut_s * hop_size : cut_e * hop_size].to(self.device)
                sub_out = self.samoye_model.inference(
                    sub_ppg, sub_vec, sub_pit, spk_wav_path, sub_len, sub_har
                )
                sub_out = sub_out[0, 0].data.cpu().detach().numpy()

                sub_out = sub_out[cut_s_out:cut_e_out]
                out_audio.extend(sub_out)
                out_index = out_index + out_chunk

            out_audio = np.asarray(out_audio)
        return out_audio
    