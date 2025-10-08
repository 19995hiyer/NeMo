import os
import torch
import torchaudio
from nemo.collections.asr.models import ASRModel

def run_transcription(audio_filepath, rttm_file_path, output_dir, asr_model_name, min_duration_for_context, context_duration):
    """
    Transcribes an audio file using speaker segments from an RTTM file,
    applying contextual padding for short segments.
    """
    print("--- Starting Manual Transcription Step with NeMo (Contextual Padding) ---")
    # NEMO_DIR = "D://NeMo//"
    # AUDIO_FILENAME = os.path.join(NEMO_DIR, "preprocessed_files_revised", "test3.wav")
    # OUTPUT_DIR = os.path.join(NEMO_DIR, "working", "diarization_output")

    base_name = os.path.splitext(os.path.basename(audio_filepath))[0]
    rttm_file_path = os.path.join(output_dir, 'pred_rttms', f'{base_name}.rttm')
    transcript_path = os.path.join(output_dir, f"{base_name}_final_transcript_contextual.txt")

    # --- 2. Configuration for Contextual Padding ---
    # # Segments shorter than this (in seconds) will be padded with surrounding audio context.
    # MIN_DURATION_FOR_CONTEXT = 1.0
    # # How much audio context (in seconds) to add to each side of a short segment.
    # CONTEXT_DURATION = 0.75
    SAMPLE_RATE = 16000

    # --- 3. Load the ASR Model Standalone using NeMo ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # ASR_MODEL = "ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large" # From Hugging Face

    print(f"Loading ASR model: {asr_model_name}")
    asr_model = ASRModel.from_pretrained(asr_model_name, map_location=device)
    asr_model.eval()
    asr_model.cur_decoder = "rnnt"
    print("Model loaded successfully.")


    # --- 4. Load the Original Audio File ---
    print(f"Loading audio file: {audio_filepath}")
    audio, sample_rate = torchaudio.load(audio_filepath)
    if sample_rate != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=SAMPLE_RATE)
        audio = resampler(audio)
    total_frames = audio.shape[1]
    print(f"Audio loaded and resampled to {SAMPLE_RATE}Hz.")

    # --- 5. Read RTTM, Slice Audio, Pad with Context if Necessary, and Transcribe ---
    segments = []
    with open(rttm_file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            start_time = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            segments.append({'start': start_time, 'duration': duration, 'speaker': speaker})

    print(f"Found {len(segments)} speech segments. Transcribing now...")

    with open(transcript_path, "w", encoding="utf-8") as transcript_file:
        for i, segment in enumerate(segments):
            start_frame = int(segment['start'] * SAMPLE_RATE)
            end_frame = start_frame + int(segment['duration'] * SAMPLE_RATE)
            
            # --- NEW CONTEXTUAL PADDING LOGIC ---
            if segment['duration'] < min_duration_for_context:
                print(f"Segment {i+1} is short ({segment['duration']:.2f}s). Applying audio context.")
                context_frames = int(context_duration * SAMPLE_RATE)

                # Calculate new start and end frames with context, ensuring they are within bounds
                contextual_start_frame = max(0, start_frame - context_frames)
                contextual_end_frame = min(total_frames, end_frame + context_frames)
                
                audio_segment = audio[:, contextual_start_frame:contextual_end_frame]
            else:
                # For longer segments, just use the original slice
                audio_segment = audio[:, start_frame:end_frame]
            # --- END CONTEXTUAL PADDING LOGIC ---

            temp_audio_path = os.path.join(output_dir, "temp_segment.wav")
            torchaudio.save(temp_audio_path, audio_segment, SAMPLE_RATE)

            # Transcribe the audio file segment
            transcription = asr_model.transcribe([temp_audio_path], batch_size=1, language_id='hi')[0][0]

            start_ts = f"{segment['start']:.2f}"
            end_ts = f"{(segment['start'] + segment['duration']):.2f}"
            output_line = f"[{start_ts} - {end_ts}] {segment['speaker']}: {transcription}"
            
            # print(output_line)
            transcript_file.write(output_line + "\n")
            
            os.remove(temp_audio_path)

    print("\n--- TRANSCRIPTION COMPLETE ---")
    print(f"Final transcript saved to: {transcript_path}")