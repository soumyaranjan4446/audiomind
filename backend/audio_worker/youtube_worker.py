# backend/audio_worker/youtube_worker.py
import os
import sys
import yt_dlp

# Force Python to recognize the root 'backend' folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Explicit import from the audio_worker module
from audio_worker.pipeline import AudioProcessor

def download_youtube_audio(url: str, output_filename: str = "youtube_temp_audio"):
    """Downloads audio from a YouTube video and converts it to .wav"""
    print(f"\n[*] Fetching YouTube Video: {url}")
    
    # Configure yt-dlp to extract audio and format it perfectly for our pipeline
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'outtmpl': output_filename,
        'quiet': True,
        'no_warnings': True
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            
        # yt-dlp automatically appends the .wav extension based on postprocessors
        final_file_path = f"{output_filename}.wav"
        print(f"✅ Audio successfully downloaded to {final_file_path}")
        return final_file_path
        
    except Exception as e:
        print(f"❌ Failed to download YouTube video: {e}")
        # Let the frontend catch this error instead of killing the entire server!
        raise e 

if __name__ == "__main__":
    # This block ONLY runs if you execute the file from the terminal directly.
    if len(sys.argv) < 3:
        print("\n❌ Missing Arguments!")
        print("💡 Usage: python audio_worker/youtube_worker.py <youtube_url> <meeting_id>")
        print("👉 Example: python audio_worker/youtube_worker.py 'https://youtube.com/watch?v=XYZ' 'lex_fridman_ep1'")
        sys.exit(1)

    YOUTUBE_URL = sys.argv[1]
    MEETING_ID = sys.argv[2]
    
    # 1. Download the audio
    audio_file_path = download_youtube_audio(YOUTUBE_URL)
    
    # 2. Spin up your existing, bulletproof pipeline
    if os.path.exists(audio_file_path):
        try:
            processor = AudioProcessor()
            # This handles the slicing, diarization, Whisper text, and Qdrant database insertion!
            processor.process_meeting(audio_file_path, MEETING_ID)
            
        finally:
            # 3. Clean up the massive .wav file so your hard drive doesn't fill up
            print(f"\n🧹 Cleaning up temporary audio file: {audio_file_path}")
            os.remove(audio_file_path)
            print("✅ Clean up complete!")