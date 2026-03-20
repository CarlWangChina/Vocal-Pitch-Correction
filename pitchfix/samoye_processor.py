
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
import crepe

class Processor:
    def __init__(self, device="cuda"):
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
        samoye.svc_inference.load_svc_model(os.path.join(SAMOYE_PATH, "sovits_spk_1700h_0020.pt"), self.samoye_model)
        self.retrieval_config = SimpleNamespace(
            enable_retrieval = False)
        self.samoye_retrieval = samoye.svc_inference.create_retrival(self.retrieval_config)
        self.samoye_model.eval()
        self.samoye_model.to(device)
        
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
                mel = mel + torch.randn_like(mel) * 0.1
                ppg = self.whisper.encoder(mel.unsqueeze(0))
                ppg = ppg.view(-1, ppg.shape[-1])[:ppgln]   # 保持 tensor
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
                mel = mel + torch.randn_like(mel) * 0.1
                ppg = self.whisper.encoder(mel.unsqueeze(0))
                ppg = ppg.view(-1, ppg.shape[-1])[:ppgln]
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
                vec = vec.view(-1, vec.shape[-1])
                vec_list.append(vec)

        if idx_s < audln:
            feats = audio[idx_s:audln]
            feats = torch.from_numpy(feats).to(self.device)
            feats = feats[None, None, :]

            if self.device != "cpu":
                feats = feats.half()

            with torch.no_grad():
                vec = self.hubert.units(feats)
                vec = vec.view(-1, vec.shape[-1])
                vec_list.append(vec)

        if len(vec_list) == 0:
            return None

        vec_all = torch.cat(vec_list, dim=0)

        if return_numpy:
            return vec_all.cpu().float().numpy()
        else:
            return vec_all
    
    @torch.inference_mode()
    def compute_f0(self, audio, sr):
        audio = self.preprocess_audio(audio, sr)
        audio = torch.tensor(np.copy(audio).astype(np.float32))[None]
        audio = audio + torch.randn_like(audio) * 0.001
        # Here we'll use a 20 millisecond hop length
        hop_length = 320
        fmin = 50
        fmax = 1000
        model = "full"
        batch_size = 512
        pitch = crepe.predict(
            audio,
            sr,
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
        logger.info("f0 shape: %s max: %s min: %s", pitch.shape, pitch.max(), pitch.min())
        return pitch
    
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
    
    def generate_batch(self, ppg, pit, vec, shift_list, spk):
        # ppg是whisper, pit是crepe, vec是hubert

        ppg = np.repeat(ppg, 2, 0)  # 320 PPG -> 160 * 2
        ppg = torch.FloatTensor(ppg)
        # ppg = torch.zeros_like(ppg)

        vec = np.repeat(vec, 2, 0)  # 320 PPG -> 160 * 2
        vec = torch.FloatTensor(vec)
        # vec = torch.zeros_like(vec)

        pitch_list = []
        for shift in shift_list:
            print("pitch shift: ", shift)
            pit_local = [item[1] for item in pit]
            if shift == 0:
                pass
            else:
                pit_local = np.array(pit_local)
                source = pit_local[pit_local > 0]
                source_ave = source.mean()
                source_min = source.min()
                source_max = source.max()
                print(
                    f"source pitch statics: mean={source_ave:0.1f}, \
                        min={source_min:0.1f}, max={source_max:0.1f}"
                )
                shift = 2 ** (shift / 12)
                pit_local = pit_local * shift
            pitch_list.append(pit_local)

        pit = torch.FloatTensor(np.stack(pitch_list))

        # out_audio = samoye.svc_inference.svc_infer(
        #     self.samoye_model, 
        #     self.samoye_retrieval, 
        #     spk_wav_path,
        #     pit,
        #     ppg,
        #     vec,
        #     self.samoye_config, 
        #     self.device)
        out_audio = self.svc_infer_batch(spk, pit, ppg, vec)
        return out_audio
    
    def svc_infer_batch(self, spk, pit, ppg, vec):
        batch_size = pit.size()[0]
        len_pit = pit.size()[1]
        len_vec = vec.size()[0]
        len_ppg = ppg.size()[0]
        len_min = min(len_pit, len_vec)
        len_min = min(len_min, len_ppg)
        pit = pit[:, :len_min]
        vec = vec[:len_min, :]
        ppg = ppg[:len_min, :]

        with torch.no_grad():
            source = pit.to(self.device)
            source = self.samoye_model.pitch2source(source)
            pitwav = self.samoye_model.source2wav(source)
            # write("svc_out_pit.wav", hp.data.sampling_rate, pitwav)

            hop_size = self.samoye_config.data.hop_length
            all_frame = len_min
            hop_frame = 10
            out_chunk = 2500  # 25 S
            out_index = 0
            out_audio = [[] for _ in range(batch_size)]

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
                sub_pit = pit[:, cut_s:cut_e].to(self.device)
                sub_len = torch.LongTensor([cut_e - cut_s]).to(self.device)
                sub_har = source[:, :, cut_s * hop_size : cut_e * hop_size].to(self.device)

                sub_ppg = sub_ppg.expand(batch_size, sub_ppg.shape[1], sub_ppg.shape[2])
                sub_vec = sub_vec.expand(batch_size, sub_vec.shape[1], sub_vec.shape[2])
                spk = spk.expand(batch_size, spk.shape[1])

                sub_out = self.samoye_model.inference(
                    sub_ppg, sub_vec, sub_pit, spk, sub_len, sub_har
                )

                for i in range(batch_size):
                    sub_out_batch = sub_out[i, 0].data.cpu().detach().numpy()
                    sub_out_batch = sub_out_batch[cut_s_out:cut_e_out]
                    out_audio[i].extend(sub_out_batch)
                out_index = out_index + out_chunk

            out_audio = [np.asarray(item) for item in out_audio]
        return out_audio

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
    