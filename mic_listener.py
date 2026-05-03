import sounddevice as sd
import numpy as np

class AudioCapture:
    def __init__(self, sample_rate=22050, duration=3.0, channels=1):
        self.sample_rate = sample_rate
        self.duration = duration
        self.channels = channels

    def record(self) -> np.ndarray:
        """
        Records mono audio for exactly 3 seconds at 22050 Hz.
        Returns a 1D NumPy array of the audio data.
        """
        # Calculate number of frames to record
        frames = int(self.duration * self.sample_rate)
        
        # Record audio
        recording = sd.rec(frames, samplerate=self.sample_rate, channels=self.channels, dtype='float32')
        
        # Wait until recording is finished
        sd.wait()
        
        # Return as 1D NumPy array
        return recording.flatten()
