import librosa
import numpy as np
import soundfile as sf
import whisper
from pyannote.audio import Pipeline
import os
from dotenv import load_dotenv

load_dotenv()

class AudioProcessor:
    def __init__(self):
        self.whisper_model = whisper.load_model("base")
        self.pyannote_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=os.getenv("HF_TOKEN")
        )
        self.protection_stations = {
            "SPEAKER_00": "主峰保护站",
            "SPEAKER_01": "溪谷保护站",
            "SPEAKER_02": "森林保护站",
            "SPEAKER_03": "高山草甸保护站"
        }

    def reduce_stream_noise(self, audio_path: str, output_path: str) -> str:
        y, sr = librosa.load(audio_path, sr=None)
        
        stft = librosa.stft(y)
        magnitude, phase = librosa.magphase(stft)
        
        noise_magnitude = np.mean(magnitude[:, :10], axis=1, keepdims=True)
        alpha = 2
        beta = 0.5
        mask = (magnitude > alpha * noise_magnitude).astype(float)
        mask = mask * (1 - beta) + beta
        
        enhanced_magnitude = magnitude * mask
        enhanced_stft = enhanced_magnitude * phase
        y_denoised = librosa.istft(enhanced_stft)
        
        sf.write(output_path, y_denoised, sr)
        return output_path

    def transcribe_audio(self, audio_path: str) -> str:
        result = self.whisper_model.transcribe(audio_path, language="zh")
        return result["text"]

    def diarize_speakers(self, audio_path: str) -> list:
        diarization = self.pyannote_pipeline(audio_path)
        segments = []
        
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            station = self.protection_stations.get(speaker, f"未知保护站_{speaker}")
            segments.append({
                "speaker": speaker,
                "station": station,
                "start": turn.start,
                "end": turn.end,
                "duration": turn.end - turn.start
            })
        
        return segments

    def process_audio(self, audio_path: str) -> dict:
        denoised_path = audio_path.replace(".wav", "_denoised.wav")
        self.reduce_stream_noise(audio_path, denoised_path)
        
        transcription = self.transcribe_audio(denoised_path)
        speaker_segments = self.diarize_speakers(audio_path)
        
        station_transcripts = {}
        for seg in speaker_segments:
            station = seg["station"]
            if station not in station_transcripts:
                station_transcripts[station] = []
            
            start_idx = int(seg["start"] * 16000)
            end_idx = int(seg["end"] * 16000)
            y, sr = librosa.load(denoised_path, sr=16000)
            segment_audio = y[start_idx:end_idx]
            
            temp_path = f"temp_{seg['speaker']}_{seg['start']:.0f}.wav"
            sf.write(temp_path, segment_audio, sr)
            segment_text = self.transcribe_audio(temp_path)
            os.remove(temp_path)
            
            station_transcripts[station].append(segment_text)
        
        return {
            "full_transcription": transcription,
            "speaker_segments": speaker_segments,
            "station_transcripts": {k: " ".join(v) for k, v in station_transcripts.items()}
        }
