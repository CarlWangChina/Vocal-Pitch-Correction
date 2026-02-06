from utils import get_pitch, do_samoye
import argparse
from mfa_match import f0_match_using_mfa
from f0_replace import render_f0_replace
from asr_match import process_audio_with_songid

def float_or_auto(value: str):
    if value.lower() == "auto":
        return "auto"          # 或者返回 None / 特殊对象都可以
    if value.lower() == "segmatch":
        return "segmatch"
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be a float,'segmatch' or 'auto', got: {value}"
        )
    
def main():
    parser = argparse.ArgumentParser(
        description="Samoye-based pitch / f0 alignment toolkit"
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True
    )

    # ========== samoye ==========
    p_samoye = subparsers.add_parser(
        "samoye", help="Run Samoye inference"
    )
    p_samoye.add_argument("--wav", required=True, help="Input wav")
    p_samoye.add_argument("--ref", required=True, help="Reference speaker wav")
    p_samoye.add_argument("--out", required=True, help="Output wav")
    p_samoye.add_argument("--ppg", default=None)
    p_samoye.add_argument("--vec", default=None)
    p_samoye.add_argument("--pit", default=None)
    p_samoye.add_argument("--shift", type=float, default=0)

    # ========== f0-replace ==========
    p_f0 = subparsers.add_parser(
        "f0-replace", help="Replace wav f0 using reference"
    )
    p_f0.add_argument("--ref", required=True, help="Reference wav")
    p_f0.add_argument("--wav", required=True, help="Target wav")
    p_f0.add_argument("--out", required=True, help="Output wav")

    p_f0.add_argument("--f0-ref", default=None)
    p_f0.add_argument("--f0-wav", default=None)
    p_f0.add_argument("--f0-out", default=None)
    p_f0.add_argument("--shift", type=float, default=0)
    p_f0.add_argument("--time-shift", type=float_or_auto, default=0, help="Time shift in seconds (float) or 'auto'")
    p_f0.add_argument("--f0-shift-out-path", default=None)
    p_f0.add_argument("--f0-image-out-path", default=None)
    p_f0.add_argument("--use-dtw-match", action="store_true")

    p_f0.add_argument(
        "--use-f0-compare", action="store_true",
        help="Enable octave auto matching"
    )
    p_f0.add_argument(
        "--compare-method", choices=["mean", "median", "weighted_mean", "kmeans"],
        default="median"
    )
    p_f0.add_argument(
        "--available-note-ratio", type=float, default=0.3
    )
    p_f0.add_argument(
        "--L1optimize", action="store_true",
        help="Enable L1 optimize to improve f0 matching accuracy"
    )

    # ========== mfa-f0-match ==========
    p_mfa = subparsers.add_parser(
        "mfa-f0-match", help="Match f0 using MFA TextGrid"
    )
    p_mfa.add_argument("--ref", required=True, help="Reference wav")
    p_mfa.add_argument("--wav", required=True, help="Target wav")
    p_mfa.add_argument("--out", required=True, help="Output wav")

    p_mfa.add_argument("--ref-textgrid", required=True)
    p_mfa.add_argument("--wav-textgrid", required=True)

    p_mfa.add_argument("--f0-ref", required=True)
    p_mfa.add_argument("--f0-wav", required=True)
    p_mfa.add_argument("--f0-out", required=True)
    p_mfa.add_argument("--f0-shift-out-path", default=None)

    p_mfa.add_argument(
        "--max-time-diff", type=float, default=2.0
    )

    # ========== asr-match ==========
    p_asr = subparsers.add_parser(
        "asr-match", help="Match f0 using ASR alignment"
    )
    p_asr.add_argument("--ref", required=True, help="Reference wav")
    p_asr.add_argument("--wav", required=True, help="Target wav")
    p_asr.add_argument("--out", required=True, help="Output wav")
    p_asr.add_argument("--songid", required=True, help="Song ID for ASR alignment")
    p_asr.add_argument("--shift", type=float, default=0)
    p_asr.add_argument("--time-shift", type=float_or_auto, default=0, help="Time shift in seconds (float) or 'auto'")
    p_asr.add_argument("--L1optimize", action="store_true", help="Enable L1 optimize to improve f0 matching accuracy")
    p_asr.add_argument("--shift-full-octave", action="store_true", help="Shift full octave")
    p_asr.add_argument("--use-f0-compare", action="store_true", help="Enable octave auto matching")
    p_asr.add_argument("--compare-method", choices=["mean", "median", "weighted_mean", "kmeans"], default="median")
    p_asr.add_argument("--available-note-ratio", type=float, default=0.3)
    p_asr.add_argument("--f0-ref", default=None)
    p_asr.add_argument("--f0-wav", default=None)
    p_asr.add_argument("--f0-out", default=None)
    p_asr.add_argument("--f0-shift-out-path", default=None)
    p_asr.add_argument("--f0-image-out-path", default=None)
    p_asr.add_argument("--use-dtw-match", action="store_true")
    p_asr.add_argument("--stretch-file", choices=["ref", "wav"], default="wav")

    args = parser.parse_args()

    # ========== dispatch ==========
    if args.command == "samoye":
        do_samoye(
            wave_path=args.wav,
            ref_path=args.ref,
            out_path=args.out,
            ppg_path=args.ppg,
            vec_path=args.vec,
            pit_path=args.pit,
            shift=args.shift
        )

    elif args.command == "f0-replace":
        render_f0_replace(
            ref_wave_path=args.ref,
            wav_wave_path=args.wav,
            out_wave_path=args.out,
            f0_ref_path=args.f0_ref,
            f0_wav_path=args.f0_wav,
            f0_out_path=args.f0_out,
            use_f0_compare=args.use_f0_compare,
            compare_method=args.compare_method,
            available_note_ratio=args.available_note_ratio,
            shift=args.shift,
            time_shift=args.time_shift,
            use_L1_optimize=args.L1optimize,
            f0_shift_out_path=args.f0_shift_out_path,
            f0_image_out_path=args.f0_image_out_path,
            use_dtw_match=args.use_dtw_match
        )

    elif args.command == "mfa-f0-match":
        f0_match_using_mfa(
            args.ref_textgrid,
            args.wav_textgrid,
            args.f0_ref,
            args.f0_wav,
            args.f0_out,
            max_time_diff=args.max_time_diff
        )
        do_samoye(
            args.wav,
            args.ref,
            args.out,
            pit_path=args.f0_out,
            shift=0
        )
    elif args.command == "asr-match":
        process_audio_with_songid(
            ref_wave_path=args.ref,
            wav_wave_path=args.wav,
            out_wave_path=args.out,
            songid=args.songid,
            stretch_file=args.stretch_file,
            f0_ref_path=args.f0_ref,
            f0_wav_path=args.f0_wav,
            f0_out_path=args.f0_out,
            f0_shift_out_path=args.f0_shift_out_path,
            f0_image_out_path=args.f0_image_out_path,
            use_f0_compare=args.use_f0_compare,
            compare_method=args.compare_method,
            available_note_ratio=args.available_note_ratio,
            shift=args.shift,
            time_shift=args.time_shift,
            use_L1_optimize=args.L1optimize,
            shift_full_octave=args.shift_full_octave,
            use_dtw_match=args.use_dtw_match
        )


if __name__ == "__main__":
    main()
