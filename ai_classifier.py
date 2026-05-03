import os
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

class AcousticModel:
    def __init__(self, weights_path="motor_anomaly_cnn.pth"):
        # Initialize a lightweight MobileNetV2 configured for 2 classes (0: Healthy, 1: Anomaly)
        self.model = mobilenet_v2(weights=None, num_classes=2)
        
        # Modify the first layer to accept 1 input channel instead of 3
        self.model.features[0][0] = nn.Conv2d(
            in_channels=1, 
            out_channels=32, 
            kernel_size=3, 
            stride=2, 
            padding=1, 
            bias=False
        )
        
        # Load dummy weights from hypothetical file
        if os.path.exists(weights_path):
            try:
                # Load weights map location to 'cuda' to align with the destination device
                self.model.load_state_dict(torch.load(weights_path, map_location='cuda'))
                print(f"Loaded weights from {weights_path}")
            except Exception as e:
                print(f"Error loading weights: {e}")
        else:
            print(f"Warning: Hypothetical weights file '{weights_path}' not found. Using untrained weights.")
            
        # Ensure the model is sent to the GPU
        self.model = self.model.to('cuda')
        
        # Set to evaluation mode for inference
        self.model.eval()

    def predict_anomaly(self, spectrogram_tensor):
        """
        Predicts if an anomaly is present in the acoustic data.
        
        Args:
            spectrogram_tensor: (1, Height, Width) input from audio processor.
            
        Returns:
            tuple: (bool: True if Anomaly > 0.85, float: Confidence score)
        """
        # Ensure we have a float32 torch tensor
        if not isinstance(spectrogram_tensor, torch.Tensor):
            spectrogram_tensor = torch.tensor(spectrogram_tensor, dtype=torch.float32)
            
        # Add batch dimension to match PyTorch's expected (B, C, H, W) format
        if spectrogram_tensor.dim() == 3:
            spectrogram_tensor = spectrogram_tensor.unsqueeze(0)
            
        # Move input tensor to GPU
        spectrogram_tensor = spectrogram_tensor.to('cuda')
        
        with torch.no_grad():
            # Pass the tensor through the model
            outputs = self.model(spectrogram_tensor)
            
            # Get output probabilities
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Extract probability for the 'Anomaly' class (index 1)
            anomaly_prob = probabilities[0, 1].item()
            
        # Check threshold
        if anomaly_prob > 0.85:
            return True, anomaly_prob
        else:
            return False, anomaly_prob
