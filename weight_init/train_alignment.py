"""Training entry for the exact-initialized keypoint + DTW alignment model.

Hard waveform edits and hard DTW remain inference operations. DTW training uses
Soft-DTW; keypoint training uses soft nearest-neighbor and soft-inlier surrogate
losses around the classical solution. Alternating mode updates both stages but
does not backpropagate through waveform resampling or discrete frame copying.
"""

import argparse
import json
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from neural_dtw import soft_dtw
from neural_pipeline import NeuralAlignmentPipeline


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / "data/audio_ori_ext/m4singer"
ORI_DIR = DATA / "Alto-5#有一种悲伤"
REF_DIR = DATA / "Alto-3#有一种悲伤"


def load_audio(path, sample_rate):
    wav, source_rate = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1, dtype=np.float32)
    if source_rate != sample_rate:
        wav = librosa.resample(wav, orig_sr=source_rate, target_sr=sample_rate)
    return np.ascontiguousarray(wav, dtype=np.float32)


def to16(wav, sample_rate):
    wav16 = librosa.resample(wav, orig_sr=sample_rate, target_sr=16000)
    return np.ascontiguousarray(wav16, dtype=np.float32)


def soft_nearest_distance(points, references, temperature):
    """Differentiable nearest-reference distance, normalized by reference count."""
    if len(references) == 0:
        raise ValueError("references must not be empty")
    distances = (points[:, None] - references[None, :]).abs()
    log_normalizer = math.log(references.shape[0])
    return -temperature * (
        torch.logsumexp(-distances / temperature, dim=1) - log_normalizer
    )


def keypoint_surrogate_loss(model, state, args):
    global_residual, segment_residuals = model.keypoint.residual_shifts(
        state["ori_curve"], state["ref_curve"], state["plans"]
    )
    zero = global_residual * 0.0
    global_loss = zero
    bound_loss = zero

    ori_peaks = np.asarray(state["peaks_ori_sec"], dtype=np.float32)
    ref_peaks = np.asarray(state["peaks_ref_sec"], dtype=np.float32)
    if len(ori_peaks) and len(ref_peaks):
        ori = torch.as_tensor(ori_peaks, dtype=torch.float32)
        ref = torch.as_tensor(ref_peaks, dtype=torch.float32)
        distance = soft_nearest_distance(
            ori + global_residual, ref, args.global_distance_temp
        )
        global_loss = distance.mean()
        bound = float(model.keypoint.global_bound_sec)
        actual_shift = state["global_shift_classic_sec"] + global_residual
        bound_loss = bound_loss + torch.relu(actual_shift - bound) ** 2
        bound_loss = bound_loss + torch.relu(-bound - actual_shift) ** 2

    segment_loss = zero
    segment_count = 0
    residual_penalty = global_residual**2
    tolerance = float(model.keypoint.inlier_tolerance_sec) * model.keypoint.sample_rate
    sample_rate = model.keypoint.sample_rate

    for plan, residual in zip(state["plans"], segment_residuals):
        residual_penalty = residual_penalty + residual**2
        ori_np = plan["ori_peaks_samples"]
        ref_np = plan["ref_peaks_samples"]
        if len(ori_np) == 0 or len(ref_np) == 0:
            continue
        ori = torch.as_tensor(ori_np, dtype=torch.float32)
        ref = torch.as_tensor(ref_np, dtype=torch.float32)
        shift = plan["raw_shift_samples"] + residual * sample_rate
        distance = soft_nearest_distance(
            ori + shift, ref, args.segment_distance_temp_samples
        )
        inliers = torch.sigmoid(
            (tolerance - distance) / args.segment_inlier_temp_samples
        )
        segment_loss = segment_loss - inliers.mean()
        segment_count += 1
        bound_loss = bound_loss + (
            torch.relu(shift - plan["k_max_samples"]) / sample_rate
        ) ** 2
        bound_loss = bound_loss + (
            torch.relu(plan["k_min_samples"] - shift) / sample_rate
        ) ** 2

    if segment_count:
        segment_loss = segment_loss / segment_count
    total = (
        args.global_loss_weight * global_loss
        + args.segment_loss_weight * segment_loss
        + args.residual_regularization * residual_penalty
        + args.bound_loss_weight * bound_loss
    )
    metrics = {
        "global_residual_sec": float(global_residual.detach()),
        "mean_abs_segment_residual_sec": float(
            torch.stack([x.abs() for x in segment_residuals]).mean().detach()
        )
        if segment_residuals
        else 0.0,
        "global_soft_loss": float(global_loss.detach()),
        "segment_soft_loss": float(segment_loss.detach()),
        "bound_loss": float(bound_loss.detach()),
    }
    return total, metrics


def dtw_soft_loss(model, example, args):
    ori = torch.from_numpy(example["ori_features"])
    ref = torch.from_numpy(example["ref_features"])
    cost = model.dtw.cost_matrix(ori, ref)
    value = soft_dtw(
        cost,
        band_rad=model.dtw.band_rad(*cost.shape),
        tau=args.soft_dtw_tau,
    )
    value = value / cost.shape[0]
    identity = torch.eye(model.dtw.feature_dim)
    identity_penalty = torch.mean((model.dtw.proj.weight - identity) ** 2)
    identity_penalty = identity_penalty + torch.mean(model.dtw.proj.bias**2)
    total = value + args.identity_regularization * identity_penalty
    return total, float(value.detach())


def prepare_examples(model, extractor, args):
    examples = []
    need_dtw_features = args.stage in ("dtw", "alternating")
    for index, clip in enumerate(args.clips):
        ori_path = ORI_DIR / clip
        ref_path = REF_DIR / clip
        ori_wav = load_audio(ori_path, args.sample_rate)
        ref_wav = load_audio(ref_path, args.sample_rate)
        ori_f0, _ = extractor.f0(load_audio(ori_path, 16000))
        ref_f0, _ = extractor.f0(load_audio(ref_path, 16000))
        with torch.no_grad():
            baseline = model.keypoint(
                ori_wav, ref_wav, ori_f0, ref_f0, use_residual=False
            )

        example = {"clip": clip, "keypoint_state": baseline}
        if need_dtw_features:
            def extract_features(wav):
                wav16 = to16(wav, args.sample_rate)
                return (
                    extractor.ppg(wav16)
                    if args.feature == "whisper"
                    else extractor.vec(wav16)
                )

            torch.manual_seed(args.seed + index)
            ori_features = extract_features(baseline["waveform"])
            ref_features = extract_features(ref_wav)
            min_len = min(len(ori_features), len(ref_features))
            if args.max_frames > 0:
                min_len = min(min_len, args.max_frames)
            if min_len < 2:
                raise ValueError(f"{clip}: not enough feature frames for training")
            example["ori_features"] = np.ascontiguousarray(
                ori_features[:min_len], dtype=np.float32
            )
            example["ref_features"] = np.ascontiguousarray(
                ref_features[:min_len], dtype=np.float32
            )
        examples.append(example)
        print(f"prepared {clip}", flush=True)
    return examples


def configure_training(model, args):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    optimizers = {}
    if args.stage in ("dtw", "alternating"):
        model.dtw.proj.weight.requires_grad_(True)
        model.dtw.proj.bias.requires_grad_(True)
        optimizers["dtw"] = torch.optim.Adam(
            model.dtw.proj.parameters(), lr=args.dtw_lr
        )
    if args.stage in ("keypoint", "alternating"):
        for parameter in model.keypoint.parameters():
            parameter.requires_grad_(True)
        optimizers["keypoint"] = torch.optim.Adam(
            [
                parameter
                for parameter in model.keypoint.parameters()
                if parameter.requires_grad
            ],
            lr=args.keypoint_lr,
        )
    return optimizers


def parameter_snapshot(model):
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def parameter_delta(model, initial):
    result = {}
    for name, parameter in model.named_parameters():
        if name in initial:
            result[name] = float(
                torch.linalg.vector_norm(parameter.detach() - initial[name])
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("dtw", "keypoint", "alternating"), default="alternating")
    parser.add_argument("--feature", choices=("whisper", "hubert"), default="whisper")
    parser.add_argument("--device", default="cuda:2", help="feature extractor device")
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--clips", nargs="+", default=["0001.wav"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--dtw-lr", type=float, default=1e-3)
    parser.add_argument("--keypoint-lr", type=float, default=1e-3)
    parser.add_argument("--soft-dtw-tau", type=float, default=0.05)
    parser.add_argument("--identity-regularization", type=float, default=1e-3)
    parser.add_argument("--global-distance-temp", type=float, default=0.02)
    parser.add_argument("--segment-distance-temp-samples", type=float, default=480.0)
    parser.add_argument("--segment-inlier-temp-samples", type=float, default=480.0)
    parser.add_argument("--global-loss-weight", type=float, default=1.0)
    parser.add_argument("--segment-loss-weight", type=float, default=1.0)
    parser.add_argument("--residual-regularization", type=float, default=1e-3)
    parser.add_argument("--bound-loss-weight", type=float, default=10.0)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    feature_dim = 1280 if args.feature == "whisper" else 256
    checkpoint = Path(args.checkpoint) if args.checkpoint else ROOT / f"initial_alignment_pipeline_{args.feature}.pt"
    output = Path(args.output) if args.output else ROOT / f"trained_alignment_{args.stage}_{args.feature}.pt"
    history_path = output.with_suffix("").with_name(output.stem + "_history.json")

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = NeuralAlignmentPipeline(**payload["config"])
    if model.dtw.feature_dim != feature_dim:
        raise ValueError("checkpoint feature dimension does not match --feature")
    model.load_state_dict(payload["model_state_dict"])
    model.train()
    optimizers = configure_training(model, args)
    initial_parameters = parameter_snapshot(model)

    import sys

    sys.path.insert(0, str(PROJECT / "script/data_preprocess/audio_align"))
    from samoye_feats import SamoyeExtractor

    need = ("f0", "ppg") if args.feature == "whisper" else ("f0", "vec")
    extractor = SamoyeExtractor(PROJECT / "samoye", device=args.device, need=need)
    examples = prepare_examples(model, extractor, args)

    history = []
    for epoch in range(args.epochs):
        for example in examples:
            record = {"epoch": epoch + 1, "clip": example["clip"]}
            if args.stage in ("dtw", "alternating"):
                optimizers["dtw"].zero_grad()
                loss, raw_soft = dtw_soft_loss(model, example, args)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.dtw.proj.parameters(), args.gradient_clip
                )
                optimizers["dtw"].step()
                record["dtw_loss"] = float(loss.detach())
                record["soft_dtw_per_frame"] = raw_soft

            if args.stage in ("keypoint", "alternating"):
                optimizers["keypoint"].zero_grad()
                loss, metrics = keypoint_surrogate_loss(
                    model, example["keypoint_state"], args
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.keypoint.parameters() if p.requires_grad],
                    args.gradient_clip,
                )
                optimizers["keypoint"].step()
                record["keypoint_loss"] = float(loss.detach())
                record.update(metrics)

            history.append(record)
            print(json.dumps(record), flush=True)

    deltas = parameter_delta(model, initial_parameters)
    model.eval()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": model.get_config(),
            "training": {
                "args": vars(args),
                "initial_checkpoint": str(checkpoint),
                "parameter_delta_l2": deltas,
                "note": "Alternating training uses fixed baseline features; no gradient crosses hard waveform edits.",
            },
        },
        output,
    )
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "checkpoint": str(output),
                "history": str(history_path),
                "parameter_delta_l2": deltas,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
