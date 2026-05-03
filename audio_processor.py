import librosa
import numpy as np

def generate_mel_spectrogram(audio_array, sample_rate=22050):
    """
    Generates a normalized Mel spectrogram from an audio array.
    
    Args:
        audio_array (np.ndarray): 1D numpy array of audio data.
        sample_rate (int): Sample rate of the audio data.
        
    Returns:
        np.ndarray: Reshaped spectrogram with shape (1, Height, Width) formatted for PyTorch CNNs.
    """
    # 1. Generate Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=audio_array, sr=sample_rate)
    
    # 2. Convert power spectrogram to decibels
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # 3. Normalize the resulting 2D NumPy matrix so pixel values are between 0 and 1
    min_val = mel_spec_db.min()
    max_val = mel_spec_db.max()
    
    if max_val > min_val:
        mel_spec_normalized = (mel_spec_db - min_val) / (max_val - min_val)
    else:
        # Prevent division by zero if all values are identical
        mel_spec_normalized = np.zeros_like(mel_spec_db)
        
    # 4. Reshape into a 3D tensor format (1, Height, Width) mimicking a single-channel image
    mel_spec_reshaped = np.expand_dims(mel_spec_normalized, axis=0)
    
    return mel_spec_reshaped
