import time
from mic_listener import AudioCapture
from audio_processor import generate_mel_spectrogram
from ai_classifier import AcousticModel
from alert_system import send_maintenance_alert

MACHINE_ID = 'Motor_Pump_04'

def main():
    print("Initializing Industrial Acoustic Predictive Maintenance System...")
    
    # 1. Instantiate modules
    audio_capture = AudioCapture()
    model = AcousticModel()
    
    print(f"System initialized and active. Continuously monitoring machine: {MACHINE_ID}\n")
    
    try:
        while True:
            # 2. Call audio capture to get 3 seconds of live sound
            audio_data = audio_capture.record()
            
            # 3. Pass the audio data to generate the 3D Mel spectrogram tensor
            spectrogram_tensor = generate_mel_spectrogram(audio_data, sample_rate=audio_capture.sample_rate)
            
            # 4. Pass the tensor through the model to check for an anomaly
            is_anomaly, confidence = model.predict_anomaly(spectrogram_tensor)
            
            # 5. Respond based on the AI's classification
            if is_anomaly:
                print(f"\n[SEVERE WARNING] Anomaly detected! Probability: {confidence*100:.2f}%")
                
                # Trigger the webhook alert
                send_maintenance_alert(MACHINE_ID, confidence)
                
                # Sleep for 60 seconds to avoid spamming alerts
                print("Initiating 60-second cooldown period before resuming monitoring...\n")
                time.sleep(60)
            else:
                print(f"System Nominal (Anomaly Probability: {confidence*100:.2f}%)")
                
    except KeyboardInterrupt:
        print("\nSystem termination requested. Shutting down gracefully.")

if __name__ == "__main__":
    main()
