"""
BoxBox gRPC Inference Server
Loads the trained PPO model and serves strategy recommendations.
Target: sub-200ms inference latency.
"""

import sys
import os
import time
from concurrent import futures

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grpc
import numpy as np
from stable_baselines3 import PPO
from prometheus_client import start_http_server, Counter, Histogram, Gauge

from inference import strategy_pb2
from inference import strategy_pb2_grpc

# ─── Prometheus Metrics ──────────────────────────────────

INFERENCE_LATENCY = Histogram(
    "boxbox_inference_latency_ms",
    "Inference latency in milliseconds",
    buckets=[1, 5, 10, 25, 50, 100, 200, 500]
)

INFERENCE_COUNT = Counter(
    "boxbox_inference_total",
    "Total number of inference requests"
)

ACTION_DISTRIBUTION = Counter(
    "boxbox_action_total",
    "Count of each recommended action",
    ["action"]
)

MODEL_CONFIDENCE = Gauge(
    "boxbox_model_confidence",
    "Latest model confidence score"
)

ACTIVE_REQUESTS = Gauge(
    "boxbox_active_requests",
    "Number of currently active inference requests"
)

# ─── Action Mapping ──────────────────────────────────────

ACTION_NAMES = {
    0: "STAY_OUT",
    1: "PIT_SOFT",
    2: "PIT_MEDIUM",
    3: "PIT_HARD",
}

# ─── Service Implementation ──────────────────────────────

class StrategyServicer(strategy_pb2_grpc.StrategyServiceServicer):

    def __init__(self, model_path):
        print(f"Loading model from {model_path}...")
        self.model = PPO.load(model_path)
        print("Model loaded successfully.")

    def GetRecommendation(self, request, context):
        ACTIVE_REQUESTS.inc()
        INFERENCE_COUNT.inc()
        start_time = time.time()

        obs = np.array([
            request.lap_progress,
            request.tire_compound,
            request.tire_life,
            request.degradation_rate,
            request.position,
            request.gap_ahead,
            request.gap_behind,
            request.is_safety_car,
            request.track_temp,
        ], dtype=np.float32)

        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
        obs = np.clip(obs, 0.0, 1.0)

        action, _ = self.model.predict(obs, deterministic=True)
        action = int(action)

        obs_tensor = self.model.policy.obs_to_tensor(obs.reshape(1, -1))[0]
        distribution = self.model.policy.get_distribution(obs_tensor)
        probs = distribution.distribution.probs.detach().numpy()[0]

        latency_ms = (time.time() - start_time) * 1000

        # Record metrics
        INFERENCE_LATENCY.observe(latency_ms)
        ACTION_DISTRIBUTION.labels(action=ACTION_NAMES[action]).inc()
        MODEL_CONFIDENCE.set(float(probs[action]))
        ACTIVE_REQUESTS.dec()

        return strategy_pb2.StrategyRecommendation(
            recommended_action=ACTION_NAMES[action],
            confidence=float(probs[action]),
            stay_out_prob=float(probs[0]),
            pit_soft_prob=float(probs[1]),
            pit_medium_prob=float(probs[2]),
            pit_hard_prob=float(probs[3]),
            inference_latency_ms=round(latency_ms, 2),
        )


# ─── Server Setup ────────────────────────────────────────

def serve():
    model_path = os.getenv("MODEL_PATH", "models/best/best_model")
    grpc_port = os.getenv("GRPC_PORT", "50051")
    metrics_port = 9092

    # Start Prometheus metrics endpoint
    start_http_server(metrics_port)
    print(f"Prometheus metrics available at http://localhost:{metrics_port}/metrics")

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    strategy_pb2_grpc.add_StrategyServiceServicer_to_server(
        StrategyServicer(model_path), server
    )
    server.add_insecure_port(f"[::]:{grpc_port}")
    server.start()
    print(f"gRPC server running on port {grpc_port}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()