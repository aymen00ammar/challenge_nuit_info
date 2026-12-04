# AI-Powered Smart Knee System

This repository contains the software architecture for an AI-powered smart knee prediction system using PyTorch. The goal is to predict knee joint movement (angle) in real-time based on previous time-series biomechanical data.

## Project Architecture

- **Data Pipeline:** Sliding window approach taking 20 previous time steps to predict the future state.
- **Model:** Stacked Unidirectional LSTM (ideal for real-time temporal inference).
- **Inference Strategy:** Rolling buffer (Deque) taking constant $O(1)$ updates and continuous evaluation.

## Getting Started

### 1. Installation
Install the required dependencies using pip:
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
Place your raw multivariate gait dataset into `data/raw/` (name it `train_data.csv`, `val_data.csv`, `test_data.csv`).
*(If no data is present, the script will generate simulated data for demonstration).*

### 3. Training
Run the training script. This will normalize the data, train the Stacked LSTM, and save the best weights to the `models/` directory.
```bash
python -m src.train
```

### 4. Evaluation
Evaluate the model against the test set. Calculates RMSE and MAE in degrees.
```bash
python -m src.evaluate
```

### 5. Real-Time Inference Simulation
Simulate how the system will behave on actual hardware receiving continuous sensor points:
```bash
python -m src.inference
```

---

## Local AI Chatbot Agent (Ollama + llama3.1)

The application includes a local AI chatbot assistant to help users monitor the prosthesis, explain IMU sensors, battery, connection status, LSTM predictions, and alerts.

### 1. Setup Ollama
To run the assistant, you must install and run Ollama locally:
1. Download and install Ollama from [ollama.com](https://ollama.com).
2. Start the Ollama service:
   ```bash
   ollama serve
   ```
3. Pull the required `llama3.1` model:
   ```bash
   ollama pull llama3.1
   ```

### 2. Environment Configuration
Ensure your `.env` file in the root directory contains the following configuration:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1
```

### 3. Launching the Backend Server
The FastAPI backend server acts as a proxy to Ollama, manages per-user chat histories in memory, and applies safety guardrails.

1. Ensure requirements are installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the server:
   ```bash
   python chatbot_server.py
   ```
   *The server runs on `http://localhost:8000`.*

### 4. Launching the Frontend
1. Navigate to the frontend directory, install dependencies, and run:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
2. Log in using the admin account (`admin` / `admin123`) to view the interactive dashboard.
3. Click the pulsing robot icon 🤖 at the bottom right to chat with the assistant.

### Features & Safety Guardrails
- **Automated Context Injection:** The chatbot receives live context from the dashboard (battery level, real-time actual angle, LSTM predicted angle, sensor status, alerts) and can explain prosthesis status immediately.
- **Safety Medical Redirection:** If the user asks about pain, injury, medical diagnoses, or rehabilitation plans, the assistant is hardcoded to redirect the user to a medical professional.
- **Local & Private:** Zero cloud API usage. All data remains on the local machine.

