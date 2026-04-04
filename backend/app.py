"""
BoxBox Flask Backend
REST API + WebSocket streaming for the dashboard.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request
from flask_socketio import SocketIO, emit
import grpc
import numpy as np

from inference import strategy_pb2
from inference import strategy_pb2_grpc
from configs.settings import settings

# ─── App Setup ───────────────────────────────────────────

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["SECRET_KEY"] = settings.JWT_SECRET
socketio = SocketIO(app, cors_allowed_origins="*")

# ─── gRPC Client ─────────────────────────────────────────

GRPC_CHANNEL = None
GRPC_STUB = None


def get_grpc_stub():
    """Lazy connect to gRPC inference server."""
    global GRPC_CHANNEL, GRPC_STUB
    if GRPC_STUB is None:
        host = os.getenv("GRPC_HOST", "localhost")
        port = os.getenv("GRPC_PORT", "50051")
        GRPC_CHANNEL = grpc.insecure_channel(f"{host}:{port}")
        GRPC_STUB = strategy_pb2_grpc.StrategyServiceStub(GRPC_CHANNEL)
    return GRPC_STUB


# ─── REST Endpoints ──────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "service": "boxbox-api"})


@app.route("/api/recommend", methods=["POST"])
def get_recommendation():
    """
    Get a single strategy recommendation.
    Expects JSON with the 9 state features.
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        state = strategy_pb2.RaceState(
            lap_progress=float(data.get("lap_progress", 0)),
            tire_compound=float(data.get("tire_compound", 0)),
            tire_life=float(data.get("tire_life", 0)),
            degradation_rate=float(data.get("degradation_rate", 0)),
            position=float(data.get("position", 0)),
            gap_ahead=float(data.get("gap_ahead", 0)),
            gap_behind=float(data.get("gap_behind", 0)),
            is_safety_car=float(data.get("is_safety_car", 0)),
            track_temp=float(data.get("track_temp", 0)),
        )

        stub = get_grpc_stub()
        response = stub.GetRecommendation(state)

        return jsonify({
            "action": response.recommended_action,
            "confidence": round(response.confidence, 4),
            "probabilities": {
                "STAY_OUT": round(response.stay_out_prob, 4),
                "PIT_SOFT": round(response.pit_soft_prob, 4),
                "PIT_MEDIUM": round(response.pit_medium_prob, 4),
                "PIT_HARD": round(response.pit_hard_prob, 4),
            },
            "inference_latency_ms": response.inference_latency_ms,
        })

    except grpc.RpcError as e:
        return jsonify({"error": f"Inference server error: {e.details()}"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict", methods=["POST"])
def predict():
    """Get PPO prediction for any race state."""
    from stable_baselines3 import PPO
    import numpy as np
    import time

    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        model = PPO.load("models/best/best_model")
    except Exception:
        model = PPO.load("models/boxbox_ppo_v1")

    obs = np.array([
        float(data.get("lap_progress", 0)),
        float(data.get("tire_compound", 0)),
        float(data.get("tire_life", 0)),
        float(data.get("degradation", 0)),
        float(data.get("position", 0)),
        float(data.get("gap_ahead", 0)),
        float(data.get("gap_behind", 0)),
        float(data.get("safety_car", 0)),
        float(data.get("track_temp", 0)),
    ], dtype=np.float32)

    obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
    obs = np.clip(obs, 0.0, 1.0)

    start = time.time()
    action, _ = model.predict(obs, deterministic=True)
    latency = (time.time() - start) * 1000

    obs_tensor = model.policy.obs_to_tensor(obs.reshape(1, -1))[0]
    dist = model.policy.get_distribution(obs_tensor)
    probs = dist.distribution.probs.detach().numpy()[0]

    actions = {0: "STAY_OUT", 1: "PIT_SOFT", 2: "PIT_MEDIUM", 3: "PIT_HARD"}

    return jsonify({
        "action": actions[int(action)],
        "confidence": round(float(probs[int(action)]) * 100, 1),
        "probabilities": {
            "STAY_OUT": round(float(probs[0]) * 100, 1),
            "PIT_SOFT": round(float(probs[1]) * 100, 1),
            "PIT_MEDIUM": round(float(probs[2]) * 100, 1),
            "PIT_HARD": round(float(probs[3]) * 100, 1),
        },
        "latency_ms": round(latency, 2),
    })

@app.route("/")
def index():
    """Serve the interactive demo page."""
    return app.send_static_file("index.html")

@app.route("/api/simulate", methods=["POST"])
def simulate_race():
    """
    Simulate an entire race and return lap-by-lap recommendations.
    Used for demo mode when no live race is happening.
    """
    from rl_environment.race_env import F1RaceEnv, ACTION_NAMES
    from stable_baselines3 import PPO

    env = F1RaceEnv()
    model = PPO.load("models/best/best_model")

    obs, info = env.reset()
    race_name = env.race.race_name
    driver = env.driver_code
    total_laps = env.total_laps

    results = []
    for lap in range(total_laps):
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        obs, reward, terminated, truncated, info = env.step(action)

        results.append({
            "lap": info["lap"],
            "action": ACTION_NAMES[action],
            "position": info["position"],
            "tire": info["tire"],
            "tire_life": info["tire_life"],
            "degradation": round(info["degradation"], 4),
            "reward": round(reward, 2),
            "pit_count": info["pit_count"],
        })

        if terminated:
            break

    env.close()

    return jsonify({
        "race": race_name,
        "driver": driver,
        "total_laps": total_laps,
        "final_position": results[-1]["position"],
        "total_pit_stops": results[-1]["pit_count"],
        "laps": results,
    })


# ─── WebSocket Events ────────────────────────────────────

@socketio.on("connect")
def handle_connect():
    """Client connected to WebSocket."""
    print("Dashboard client connected")
    emit("status", {"message": "Connected to BoxBox"})


@socketio.on("start_simulation")
def handle_start_simulation(data):
    """
    Stream a race simulation lap by lap over WebSocket.
    Dashboard receives updates in real time.
    """
    from rl_environment.race_env import F1RaceEnv, ACTION_NAMES
    from stable_baselines3 import PPO

    env = F1RaceEnv()
    model = PPO.load("models/best/best_model")

    obs, info = env.reset()

    emit("race_info", {
        "race": env.race.race_name,
        "driver": env.driver_code,
        "total_laps": env.total_laps,
    })

    for lap in range(env.total_laps):
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        obs, reward, terminated, truncated, info = env.step(action)

        emit("lap_update", {
            "lap": info["lap"],
            "action": ACTION_NAMES[action],
            "position": info["position"],
            "tire": info["tire"],
            "tire_life": info["tire_life"],
            "degradation": round(info["degradation"], 4),
            "reward": round(reward, 2),
            "pit_count": info["pit_count"],
        })

        # Small delay to simulate real-time
        socketio.sleep(0.3)

        if terminated:
            break

    emit("race_complete", {
        "final_position": info["position"],
        "total_pit_stops": info["pit_count"],
    })

    env.close()


@socketio.on("disconnect")
def handle_disconnect():
    print("Dashboard client disconnected")


# ─── Run ─────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting BoxBox API server...")
    socketio.run(app, host="0.0.0.0", port=8000, debug=False, allow_unsafe_werkzeug=True)
