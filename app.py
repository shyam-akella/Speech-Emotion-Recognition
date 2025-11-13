import streamlit as st
import numpy as np
import joblib
import librosa

from keras.models import load_model

# ============== 1. Load All Artifacts  ==============
@st.cache_resource   # to cache the model and not reload on every run
def load_artifacts():
    # Load the trained Keras model
    model = load_model("min/emotion_model.h5")
    
    
    # Load the saved standard scaler
    scaler = joblib.load("min/standard_scaler.save")
    
    # Load the OneHotEncoder
    encoder = joblib.load("min/onehot_encoder.save")
    return model, scaler, encoder


# ============== 2. Define Required Utility Functions  ==============
# --- (Same augmentation/feature-extraction methods as your training code) ---

def noise(data):
    noise_amp = 0.035 * np.random.uniform() * np.amax(data)
    data = data + noise_amp * np.random.normal(size=data.shape[0])
    return data

def stretch(data, rate=0.8):
    return librosa.effects.time_stretch(y=data, rate=rate)

def pitch_shift(data, sampling_rate, pitch_factor=0.7):
    return librosa.effects.pitch_shift(y=data, sr=sampling_rate, n_steps=pitch_factor)

def extract_features(data, sample_rate):
    """Same feature extraction logic you used in training."""
    # ZCR
    result = np.array([])
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=data).T, axis=0)
    result = np.hstack((result, zcr))

    # Chroma_stft
    stft = np.abs(librosa.stft(data))
    chroma_stft = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
    result = np.hstack((result, chroma_stft))

    # MFCC
    mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sample_rate).T, axis=0)
    result = np.hstack((result, mfcc))

    # RMS
    rms = np.mean(librosa.feature.rms(y=data).T, axis=0)
    result = np.hstack((result, rms))

    # MelSpectogram
    mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sample_rate).T, axis=0)
    result = np.hstack((result, mel))

    return result

def get_features_inference(path):
    """
    For inference, you typically do *not* need to do data augmentation
    (noise, stretch, pitch shift) because you're not training;
    you're just getting a single best guess. 
    So let's do the same extraction as training minus augmentations.
    
    If you want to replicate EXACT training-time transformations,
    you can, but typically inference is done on the raw data alone.
    """
    data, sampling_rate = librosa.load(path, duration=2.5, offset=0.6)
    # Extract features from the raw audio only
    features = extract_features(data, sampling_rate)
    # Reshape into 2D array, because we only have *one* sample
    return np.array([features])


# ============== 3. Create an Inference Function  ==============
def predict_emotion(audio_path, model, scaler, encoder):
    # 1) Extract features from the given audio
    raw_features = get_features_inference(audio_path)
    
    # 2) Scale them (same scaler used in training)
    scaled_features = scaler.transform(raw_features)
    
    # 3) Expand dims to [batch, timesteps, features=1]
    scaled_features = np.expand_dims(scaled_features, axis=2)
    
    # 4) Model prediction
    prediction = model.predict(scaled_features)  
    # 5) Convert from one-hot to label
    predicted_label = encoder.inverse_transform(prediction)
    
    return predicted_label[0][0]  # Return the single label


# ============== 4. Streamlit UI  ==============
def main():
    st.title("Speech Emotion Recognition")
    st.write("Upload an audio file (e.g., WAV) to get the predicted emotion.")

    model, scaler, encoder = load_artifacts()

    uploaded_file = st.file_uploader("Choose an audio file", type=["wav", "mp3", "ogg"])
    
    if uploaded_file is not None:
        # Save uploaded file to a temporary location
        with open("temp_audio.wav", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Predict
        with st.spinner("Analyzing the audio..."):
            prediction = predict_emotion("temp_audio.wav", model, scaler, encoder)
        
        st.success(f"**Predicted Emotion:** {prediction}")


if __name__ == "__main__":
    main()

