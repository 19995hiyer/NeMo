import os
import torch
import os
import librosa
import numpy as np
from pydub import AudioSegment, effects
from nemo.collections.asr.models import ASRModel

# model = ASRModel.from_pretrained("ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large")
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.freeze() # inference mode
# model = model.to(device) # transfer model to device
# model.cur_decoder = "rnnt"


def preprocess_audio(input_folder, output_folder, outlier_threshold=0.9, quiet_threshold=-40, amplification_factor=1.5):
    """
    Preprocesses .wav files with a focus on outlier removal and amplification of quiet parts before normalization.

    The preprocessing steps are:
    1. Resample to 16000 Hz and convert to a mono channel.
    2. Remove high-decibel outliers by clipping.
    3. Amplify quiet audio segments.
    4. Normalize the audio.
    5. Apply dynamic range compression.
    """

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.endswith(".wav"):
            input_filepath = os.path.join(input_folder, filename)
            output_filepath = os.path.join(output_folder, filename)

            print(f"Processing {filename}...")

            # 1. Resample to 16000 Hz and convert to mono
            audio, sample_rate = librosa.load(input_filepath, sr=16000, mono=True)
            print("  - Resampled to 16000 Hz and converted to mono.")

            # 2. Remove high-decibel outliers (Clipping)
            # Any signal above the threshold will be clipped to the threshold value.
            clipped_audio = np.clip(audio, -outlier_threshold, outlier_threshold)
            print(f"  - High-decibel outliers clipped at {outlier_threshold}.")

            # Convert to pydub AudioSegment for the next steps
            audio_segment = AudioSegment(
                (clipped_audio * 32767).astype(np.int16).tobytes(),
                frame_rate=sample_rate,
                sample_width=2,
                channels=1
            )

            # 3. Amplify quiet audio segments
            # We iterate through small chunks of the audio
            chunk_size_ms = 100  # Process audio in 100ms chunks
            processed_chunks = []
            for i in range(0, len(audio_segment), chunk_size_ms):
                chunk = audio_segment[i:i + chunk_size_ms]
                # If the chunk's loudness is below the quiet_threshold, amplify it
                if chunk.dBFS < quiet_threshold:
                    processed_chunks.append(chunk + (amplification_factor * 10)) # pydub adds in dB
                else:
                    processed_chunks.append(chunk)

            # Recombine the processed chunks
            amplified_segment = sum(processed_chunks)
            print(f"  - Amplified segments below {quiet_threshold} dBFS.")


            # 4. Normalization
            normalized_segment = effects.normalize(amplified_segment)
            print("  - Normalization applied.")

            # 5. Dynamic Range Compression
            compressed_segment = effects.compress_dynamic_range(normalized_segment)
            print("  - Dynamic range compression applied.")


            # --- Save the processed file ---
            # Export the final processed audio to a file
            compressed_segment.export(output_filepath, format="wav")
            print(f"  - Saved preprocessed file to {output_filepath}")

    print("\nAll files have been processed.")


# # --- Main execution ---
# INPUT_FOLDER = "D:\\NeMo\\input_call_recordings"
# OUTPUT_FOLDER = "D:\\NeMo\\preprocessed_files"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # --- Parameters for preprocessing ---
# # Adjust these thresholds based on your specific audio data
# OUTLIER_THRESHOLD = 0.9  # Clipping threshold for amplitudes (1.0 is max)
# QUIET_THRESHOLD_DBFS = -40  # Segments quieter than this will be amplified
# AMPLIFICATION_FACTOR_DB = 1.5   # How much to amplify the quiet segments

# preprocess_audio(
#     INPUT_FOLDER,
#     OUTPUT_FOLDER,
#     outlier_threshold=OUTLIER_THRESHOLD,
#     quiet_threshold=QUIET_THRESHOLD_DBFS,
#     amplification_factor=AMPLIFICATION_FACTOR_DB
# )