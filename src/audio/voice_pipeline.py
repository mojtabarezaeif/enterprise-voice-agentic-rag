import torch
import whisper
from gtts import gTTS


class VoicePipeline:
    """
    Handles Speech-to-Text (STT) using OpenAI Whisper and Text-to-Speech (TTS) using gTTS.
    """

    def __init__(self, whisper_model_size: str = "base"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading OpenAI Whisper model ({whisper_model_size}) on {device}...")
        self.stt_model = whisper.load_model(whisper_model_size, device=device)

    def speech_to_text(self, audio_path: str) -> str:
        """Transcribes audio file to text using OpenAI Whisper."""
        if not audio_path:
            return ""
        result = self.stt_model.transcribe(audio_path)
        return result["text"].strip()

    def text_to_speech(self, text: str, output_path: str = "response_audio.mp3", lang: str = "fa"):
        """Converts text response to speech audio file using Google TTS (gTTS)."""
        if not text:
            return None
        try:
            tts_lang = "ar" if lang == "fa" else "en"
            tts = gTTS(text=text, lang=tts_lang, slow=False)
            tts.save(output_path)
            return output_path
        except Exception as e:
            print(f"gTTS Generation Error: {e}")
            return None
