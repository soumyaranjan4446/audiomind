# backend/audio_worker/pipeline.py
import os
import requests
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
import torch
import sys
import numpy as np
from pydub import AudioSegment
import warnings

# Suppress PyAnnote's annoying torchcodec warnings since we built our own bulletproof decoder
warnings.filterwarnings("ignore", message="torchcodec is not installed correctly")

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

API_URL = "http://localhost:8000/api/v1/ingest"
HF_TOKEN = os.getenv("HF_TOKEN")

class AudioProcessor:
    def __init__(self):
        print("[*] Loading AI Models into memory (this takes a moment)...")
        
        self.whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
        
        if not HF_TOKEN:
            raise ValueError("Missing HF_TOKEN in .env file.")
        
        os.environ["HF_TOKEN"] = HF_TOKEN
        
        self.diarize_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1"
        )
        
        print("[*] Models loaded successfully.")

    def _load_audio_bulletproof(self, audio_path: str):
        """Bypasses torchcodec completely using pydub and numpy."""
        print(" -> Using robust PyDub fallback for audio decoding...")
        
        audio = AudioSegment.from_file(audio_path)
        
        # --- THE 30-SECOND ISSUE IS FIXED ---
        # The 'audio = audio[:30000]' slice has been entirely removed.
        # MeetingMind will now process the full duration of the video.
        print(f" -> Audio loaded: {len(audio) / 1000.0:.2f} seconds total duration.")
        
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(16000)
        
        samples = np.array(audio.get_array_of_samples())
        
        if audio.sample_width == 2:
            samples = samples.astype(np.float32) / 32768.0
        elif audio.sample_width == 4:
            samples = samples.astype(np.float32) / 2147483648.0
            
        return samples

    def process_meeting(self, audio_path: str, meeting_id: str):
        print(f"\n🚀 Processing Audio: {audio_path}")
        
        # Load raw array into memory
        audio_array = self._load_audio_bulletproof(audio_path)
        
        # 1. Format for Pyannote (requires PyTorch Tensor dict)
        audio_in_memory = {
            "waveform": torch.from_numpy(audio_array).unsqueeze(0),
            "sample_rate": 16000
        }
        
        print(" -> Running Pyannote Diarization (This will take time for full videos)...")
        diarization = self.diarize_pipeline(audio_in_memory)
        
        # --- FIX: UNWRAP DIARIZE OUTPUT ---
        annotation = diarization
        if hasattr(diarization, 'speaker_diarization'):
            annotation = diarization.speaker_diarization
        elif not hasattr(annotation, 'itertracks'):
            if hasattr(diarization, 'annotation'):
                annotation = diarization.annotation
            elif isinstance(diarization, tuple):
                annotation = diarization[0]
            else:
                raise AttributeError(f"Failed to unwrap. Properties: {dir(diarization)}")
        # -----------------------------------
        
        speaker_timeline = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            speaker_timeline.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })

        # 2. Format for Faster-Whisper (We pass the memory array directly to bypass FFmpeg)
        print(" -> Running Whisper Transcription...")
        segments, _ = self.whisper_model.transcribe(audio_array, word_timestamps=False)
        
        print(" -> Aligning Text with Speakers and sending to Database...")
        for segment in segments:
            midpoint = (segment.start + segment.end) / 2
            
            current_speaker = "Unknown"
            for spk in speaker_timeline:
                if spk["start"] <= midpoint <= spk["end"]:
                    current_speaker = spk["speaker"]
                    break
            
            chunk_payload = {
                "meeting_id": meeting_id,
                "speaker": current_speaker,
                "text": segment.text.strip(),
                "timestamp_ms": int(segment.start * 1000)
            }
            
            try:
                res = requests.post(API_URL, json=chunk_payload)
                if res.status_code == 200:
                    print(f" ✅ [{segment.start:.2f}s] {current_speaker}: {segment.text[:40]}...")
                else:
                    print(f" ❌ Failed to ingest: {res.text}")
            except Exception as e:
                print(f" ❌ API Connection Error: Ensure backend is running. {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\n❌ Missing Audio File!")
        print("💡 Usage: python audio_worker/pipeline.py <path_to_audio_file>")
        sys.exit(1)

    TEST_AUDIO_FILE = sys.argv[1].strip('"').strip("'")
    TEST_MEETING_ID = "meeting_beta_real_audio"
    
    if not os.path.exists(TEST_AUDIO_FILE):
        print(f"\n❌ The file does not exist at this exact path: {TEST_AUDIO_FILE}")
    else:
        print(f"\n✅ Found audio file at: {TEST_AUDIO_FILE}")
        processor = AudioProcessor()
        processor.process_meeting(TEST_AUDIO_FILE, TEST_MEETING_ID)