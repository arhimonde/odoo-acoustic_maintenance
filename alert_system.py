import requests
from datetime import datetime

def send_maintenance_alert(machine_id, confidence):
    """
    Sends a mock POST request to a webhook to alert of an acoustic anomaly.
    
    Args:
        machine_id (str): Identifier for the machine.
        confidence (float): Confidence score of the anomaly (0.0 to 1.0).
    """
    webhook_url = "http://localhost:8080/api/maintenance_alert"
    
    # Format confidence as a percentage
    confidence_pct = round(confidence * 100, 2) if confidence <= 1.0 else round(confidence, 2)
    
    # Construct the JSON payload
    payload = {
        "machine_id": machine_id,
        "timestamp": datetime.now().isoformat(),
        "message": f"CRITICAL: Acoustic anomaly detected indicating impending bearing failure. Confidence: {confidence_pct}%"
    }
    
    try:
        # Send POST request with a 5-second timeout for error handling
        response = requests.post(webhook_url, json=payload, timeout=5.0)
        
        # Raise an exception for HTTP error codes
        response.raise_for_status()
        print(f"Alert successfully sent for {machine_id}.")
        return True
        
    except requests.exceptions.Timeout:
        print(f"Error: Network timeout. Failed to send alert for {machine_id} within 5 seconds.")
        return False
    except requests.exceptions.RequestException as e:
        print(f"Error: Failed to send maintenance alert due to a network or request issue: {e}")
        return False
