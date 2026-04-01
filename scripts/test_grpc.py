"""Quick test — call the gRPC inference server."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grpc
from inference import strategy_pb2
from inference import strategy_pb2_grpc

# Connect to server
channel = grpc.insecure_channel("localhost:50051")
stub = strategy_pb2_grpc.StrategyServiceStub(channel)

# Simulate: lap 25/57, medium tires, 15 laps old, moderate degradation, P5
state = strategy_pb2.RaceState(
    lap_progress=0.44,
    tire_compound=0.25,
    tire_life=0.375,
    degradation_rate=0.5,
    position=0.21,
    gap_ahead=0.1,
    gap_behind=0.05,
    is_safety_car=0.0,
    track_temp=0.4,
)

response = stub.GetRecommendation(state)

print(f"Recommended: {response.recommended_action}")
print(f"Confidence:  {response.confidence:.1%}")
print(f"Latency:     {response.inference_latency_ms:.1f}ms")
print(f"\nProbabilities:")
print(f"  STAY_OUT:   {response.stay_out_prob:.1%}")
print(f"  PIT_SOFT:   {response.pit_soft_prob:.1%}")
print(f"  PIT_MEDIUM: {response.pit_medium_prob:.1%}")
print(f"  PIT_HARD:   {response.pit_hard_prob:.1%}")