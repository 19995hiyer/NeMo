import os
import json
import torch
from omegaconf import OmegaConf
from nemo.collections.asr.models import ClusteringDiarizer

# =================================================================================
# --- 1. Configuration & Setup ---
# =================================================================================

# # --- File and Directory Paths ---
# # NOTE: Update these paths to match your system's configuration.
# NEMO_DIR = "D://NeMo//"
# AUDIO_FILENAME = os.path.join(NEMO_DIR, "preprocessed_files_revised", "test3.wav")
# OUTPUT_DIR = os.path.join(NEMO_DIR, "working", "diarization_output")

# # --- NeMo Model Names ---
# # These are pretrained models that will be downloaded by NeMo.
# SPEAKER_EMBEDDING_MODEL = "titanet_large"
# VAD_MODEL = "vad_multilingual_marblenet"
# ASR_MODEL = "ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large"

# # --- Diarization Configuration File ---
# # This file contains the base parameters for the diarization process.
# CONFIG_PATH = os.path.join(NEMO_DIR, 'examples', 'speaker_tasks', 'diarization', 'conf', 'inference', 'diar_infer_telephonic.yaml')

# # Ensure the output directory for the manifest and results exists.
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# # =================================================================================
# # --- 2. Prepare Manifest File ---
# # =================================================================================
# # The manifest file tells NeMo where to find the audio file and provides
# # metadata for the diarization task.
def run_diarization(audio_filepath, output_dir, config_path, num_speakers=2):
    """
    Runs speaker diarization on a single audio file to generate an RTTM file.
    """
    meta = {
        "audio_filepath": audio_filepath,
        "offset": 0,
        "duration": None,  # Process the entire audio file
        "label": "infer",
        "text": "-",
        "num_speakers": num_speakers,  # Set the number of speakers expected in the audio
        "rttm_filepath": None,
        "uem_filepath": None
    }


    # Create and write the manifest file.
    manifest_path = os.path.join(output_dir, "input_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(meta, f)
        f.write('\n')

    print(f"Manifest file created at: {manifest_path}")

    # =================================================================================
    # --- 3. Load and Modify NeMo Configuration ---
    # =================================================================================
    try:
        # Load the base configuration from the YAML file.
        cfg = OmegaConf.load(config_path)
        print("Base configuration loaded successfully.")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"The NeMo config file was not found at {config_path}. "
            "Please ensure the NeMo repository is cloned correctly."
        )

    # --- Customize the Configuration for Diarization ---

    # Set the device to use for computation (GPU if available, otherwise CPU).
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.device = device

    # Point the configuration to our newly created manifest file and output directory.
    cfg.diarizer.manifest_filepath = manifest_path
    cfg.diarizer.out_dir = output_dir           

    # Use the number of speakers defined in the manifest as the ground truth.
    cfg.diarizer.clustering.parameters.oracle_num_speakers = True

    # We are only performing speaker diarization, so we disable the ASR and MSDD models.
    cfg.diarizer.asr.model_path = None
    cfg.diarizer.msdd_model.model_path = None

    # --- Advanced Speaker Embedding Parameters ---
    # These parameters can be tuned for better performance on your specific audio.
    cfg.diarizer.speaker_embeddings.parameters.window_length_in_sec = [1.5, 1.25, 1.0, 0.75, 0.5]
    cfg.diarizer.speaker_embeddings.parameters.shift_length_in_sec = [0.75, 0.625, 0.5, 0.375, 0.1]
    cfg.diarizer.speaker_embeddings.parameters.multiscale_weights = [1, 1, 1, 1, 1]


    # =================================================================================
    # --- 4. Run the Diarization Process ---
    # =================================================================================

    print("\nStarting diarization process (RTTM generation only)...")

    # Initialize the ClusteringDiarizer model with our custom configuration.
    diarizer = ClusteringDiarizer(cfg=cfg)

    # Run the diarization process.
    diarizer.diarize()

    # =================================================================================
    # --- 5. Output Results ---
    # =================================================================================

    # Define the expected path for the output RTTM file.
    base_name = os.path.splitext(os.path.basename(audio_filepath))[0]
    rttm_file_path = os.path.join(output_dir, 'pred_rttms', f'{base_name}.rttm')


    print("\n--- DIARIZATION COMPLETE ---")
    print(f"Speaker timestamps have been successfully saved to: {rttm_file_path}")

    
    # Add a clear check to see if the file was actually created
    if os.path.exists(rttm_file_path):
        print(f"SUCCESS: RTTM file found at {rttm_file_path}")
        return rttm_file_path
    else:
        print(f"ERROR: RTTM file was NOT found at the expected location: {rttm_file_path}")
        # Add extra debugging info
        pred_rttms_dir = os.path.join(output_dir, 'pred_rttms')
        if os.path.exists(pred_rttms_dir):
            print(f"Contents of '{pred_rttms_dir}': {os.listdir(pred_rttms_dir)}")
        else:
            print(f"Directory '{pred_rttms_dir}' does not exist.")
        return None



