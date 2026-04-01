"""Generate traffic to populate the Grafana dashboard."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grpc
import random
import time

try:
    from inference import strategy_pb2, strategy_pb2_grpc
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)

try:
    channel = grpc.insecure_channel("localhost:50051")
    stub = strategy_pb2_grpc.StrategyServiceStub(channel)
    print("Connected to gRPC server")
except Exception as e:
    print(f"Connection error: {e}")
    sys.exit(1)

print("Sending 200 inference requests...")

success = 0
errors = 0

for i in range(200):
    try:
        state = strategy_pb2.RaceState(
            lap_progress=random.uniform(0.0, 1.0),
            tire_compound=random.choice([0.0, 0.25, 0.5]),
            tire_life=random.uniform(0.0, 1.0),
            degradation_rate=random.uniform(0.0, 1.0),
            position=random.uniform(0.0, 1.0),
            gap_ahead=random.uniform(0.0, 0.5),
            gap_behind=random.uniform(0.0, 0.3),
            is_safety_car=1.0 if random.random() < 0.1 else 0.0,
            track_temp=random.uniform(0.2, 0.8),
        )

        response = stub.GetRecommendation(state)
        success += 1

        if i % 20 == 0:
            print(f"  [{i+1}/200] {response.recommended_action} "
                  f"({response.confidence:.0%}) - {response.inference_latency_ms:.1f}ms")

    except Exception as e:
        errors += 1
        if errors <= 3:
            print(f"  Error on request {i+1}: {e}")

    time.sleep(0.05)

print(f"Done. Success: {success}, Errors: {errors}")