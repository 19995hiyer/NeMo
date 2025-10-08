import os
from preprocessing import preprocess_audio
from diarization import run_diarization
from transcription import run_transcription

# =================================================================================
# --- 1. Global Configuration & Hyperparameters ---
# =================================================================================

# --- Main Directory Paths ---
BASE_DIR = "D:\\NeMo"
INPUT_FOLDER = os.path.join(BASE_DIR, "input_call_recordings")
PREPROCESSED_FOLDER = os.path.join(BASE_DIR, "preprocessed_files")
# This is now a base directory; a subfolder will be created for each file
BASE_OUTPUT_DIR = os.path.join(BASE_DIR, "working", "pipeline_output")

# --- Preprocessing Parameters ---
PREPROCESSING_ENABLED = True
OUTLIER_THRESHOLD = 0.9
QUIET_THRESHOLD_DBFS = -40
AMPLIFICATION_FACTOR_DB = 1.5

# --- NeMo Model Names ---
SPEAKER_EMBEDDING_MODEL = "titanet_large"
VAD_MODEL = "vad_multilingual_marblenet"
ASR_MODEL_NAME = "ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large"

# --- Diarization Parameters ---
DIARIZATION_ENABLED = True
EXPECTED_NUM_SPEAKERS = 2
CONFIG_PATH = os.path.join(BASE_DIR, 'examples', 'speaker_tasks', 'diarization', 'conf', 'inference', 'diar_infer_telephonic.yaml')

# --- Transcription Parameters ---
TRANSCRIPTION_ENABLED = True
MIN_DURATION_FOR_CONTEXT = 1.0
CONTEXT_DURATION = 0.75

# =================================================================================
# --- 2. Pipeline Execution ---
# =================================================================================

def main():
    """
    Runs the full audio processing pipeline.
    """
    print("--- Starting Full Audio Processing Pipeline ---")

    # --- Step 1: Preprocessing ---
    if PREPROCESSING_ENABLED:
        print("\n--- Running Preprocessing Step ---")
        os.makedirs(PREPROCESSED_FOLDER, exist_ok=True)
        preprocess_audio(
            input_folder=INPUT_FOLDER,
            output_folder=PREPROCESSED_FOLDER,
            outlier_threshold=OUTLIER_THRESHOLD,
            quiet_threshold=QUIET_THRESHOLD_DBFS,
            amplification_factor=AMPLIFICATION_FACTOR_DB
        )
        print("--- Preprocessing Complete ---")
    else:
        print("\n--- Skipping Preprocessing Step ---")

    # --- Process each preprocessed file for diarization and transcription ---
    processed_files = sorted([f for f in os.listdir(PREPROCESSED_FOLDER) if f.endswith(".wav")])

    for filename in processed_files:
        audio_filepath = os.path.join(PREPROCESSED_FOLDER, filename)
        base_name = os.path.splitext(filename)[0]
        print(f"\n\n================ PROCESSING FILE: {filename} ================")

        # Create a unique output directory for this file to prevent overwrites
        file_specific_output_dir = os.path.join(BASE_OUTPUT_DIR, base_name)
        os.makedirs(file_specific_output_dir, exist_ok=True)


        # --- Step 2: Diarization ---
        rttm_file_path = None
        if DIARIZATION_ENABLED:
            print("\n--- Running Diarization Step ---")
            rttm_file_path = run_diarization(
                audio_filepath=audio_filepath,
                output_dir=file_specific_output_dir, # Pass the unique directory
                num_speakers=EXPECTED_NUM_SPEAKERS,
                config_path=CONFIG_PATH
            )
            # Add a secondary check here for robustness
            if rttm_file_path and os.path.exists(rttm_file_path):
                print(f"--- Diarization SUCCEEDED for {filename} ---")
            else:
                print(f"--- Diarization FAILED for {filename}. RTTM file not found. Skipping transcription. ---")
                continue # Move to the next file
        else:
            print("\n--- Skipping Diarization Step ---")
            rttm_file_path = os.path.join(file_specific_output_dir, 'pred_rttms', f'{base_name}.rttm')
            if not os.path.exists(rttm_file_path):
                 print(f"WARNING: Diarization skipped and RTTM file not found at {rttm_file_path}")
                 continue

        # --- Step 3: Transcription ---
        if TRANSCRIPTION_ENABLED:
            print("\n--- Running Transcription Step ---")
            run_transcription(
                audio_filepath=audio_filepath,
                rttm_file_path=rttm_file_path,
                output_dir=file_specific_output_dir, # Use the same unique dir
                asr_model_name=ASR_MODEL_NAME,
                min_duration_for_context=MIN_DURATION_FOR_CONTEXT,
                context_duration=CONTEXT_DURATION
            )
            print(f"--- Transcription Complete for {filename} ---")
        else:
            print("\n--- Skipping Transcription Step ---")

    print("\n--- Full Audio Processing Pipeline Finished ---")

if __name__ == "__main__":
    main()