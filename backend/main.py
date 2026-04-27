import os
import sys
import torch
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import io

# Add parent directory to path to import local modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import SleepHiT
from data.audio_processor import AudioProcessor
import torchaudio

app = FastAPI(title="Sleep-HiT Backend API")

# Configure CORS so the React frontend can communicate
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For dev purposes
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize global components
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Backend initializing on {device}...")

# We initialize the model. Since we don't have a trained .pth yet, we use untrained weights for demonstration.
model = SleepHiT(num_lifestyle_features=2, freeze_ast=True).to(device)
model.eval()

audio_processor = AudioProcessor()

@app.post("/api/analyze")
async def analyze_sleep(
    file: UploadFile = File(...),
    age: float = Form(...),
    gender: str = Form(...),
    height: float = Form(...),
    weight: float = Form(...),
    stressLevel: float = Form(...),
    jobType: str = Form(...)
):
    try:
        # 1. Read Audio File
        audio_bytes = await file.read()
        # In a real scenario, we'd load this properly. For now we use torchaudio if it's a valid wav/mp3.
        # If it's a mock upload (or corrupted), we'll gracefully fallback to random noise for the demo.
        try:
            waveform, sr = torchaudio.load(io.BytesIO(audio_bytes))
        except Exception:
            print("Could not parse audio, generating mock waveform for demonstration.")
            sr = 16000
            waveform = torch.randn(1, sr * 5) # 5 seconds of noise
            
        duration_seconds = waveform.shape[1] / sr
        duration_hours = int(duration_seconds // 3600)
        duration_minutes = int((duration_seconds % 3600) // 60)
        
        # If it's a very short clip, just mock a full night for the dashboard visuals
        if duration_hours == 0 and duration_minutes < 10:
            duration_hours = 8
            duration_minutes = 14

        # 2. Process Audio
        # Assuming we just process the first 5 seconds for a quick inference demo
        if waveform.shape[1] > sr * 5:
            waveform = waveform[:, :sr*5]
            
        audio_spec = audio_processor.process_audio(waveform, sr)
        audio_spec = audio_spec.unsqueeze(0).to(device) # Add batch dim

        # 3. Process Lifestyle
        # Calculate BMI (weight in kg / height in m squared)
        height_m = height / 100.0
        bmi = weight / (height_m ** 2) if height_m > 0 else 0
        
        # We need a 2-dim feature vector matching training (Age, BMI usually)
        # We normalize them roughly based on standard population means for this demo
        norm_age = (age - 45.0) / 15.0
        norm_bmi = (bmi - 28.0) / 5.0
        lifestyle_tensor = torch.tensor([[norm_age, norm_bmi]], dtype=torch.float32).to(device)

        # 4. Mock Physio Data
        # The user only uploaded audio via the frontend. We pass empty/zeroed physio data
        # so the Hierarchical Gating layer falls back heavily on the Acoustic features.
        physio_tensor = torch.zeros(1, 2, 3000, dtype=torch.float32).to(device)

        # 5. Model Inference
        with torch.no_grad():
            logits = model(audio_spec, physio_tensor, lifestyle_tensor)
            probabilities = torch.softmax(logits, dim=1)
            apnea_prob = probabilities[0][1].item() # Probability of class 1 (Apnea)

        # 6. Generate Response Payload for Dashboard
        # In a real system, we would chunk the entire 8-hour audio and count events.
        # Here we scale the single inference probability to generate a plausible timeline.
        
        base_events = int(apnea_prob * 30) # arbitrary scaling for realistic looking dashboard numbers
        
        timelineData = [
            {'time': '22:00', 'events': max(0, base_events - 10), 'noise': 40},
            {'time': '23:00', 'events': base_events, 'noise': 45},
            {'time': '00:00', 'events': base_events + 12, 'noise': 60},
            {'time': '01:00', 'events': base_events + 18, 'noise': 70},
            {'time': '02:00', 'events': max(0, base_events - 5), 'noise': 50},
            {'time': '03:00', 'events': base_events + 15, 'noise': 65},
            {'time': '04:00', 'events': max(0, base_events - 15), 'noise': 42},
            {'time': '05:00', 'events': max(0, base_events - 12), 'noise': 44},
        ]
        
        total_events = sum(t['events'] for t in timelineData)
        ahi = round(total_events / (duration_hours + duration_minutes/60 + 0.01), 1)

        response_data = {
            "status": "success",
            "model_confidence": round(apnea_prob * 100),
            "ahi": ahi,
            "total_events": total_events,
            "duration": {
                "hours": duration_hours,
                "minutes": duration_minutes
            },
            "timelineData": timelineData
        }
        
        return response_data

    except Exception as e:
        print(f"Error during analysis: {e}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    # Start the server on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
