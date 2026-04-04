# 🏎️ BoxBox — F1 Pit Stop Strategy Optimizer

A real-time reinforcement learning system that optimizes F1 pit stop strategy lap-by-lap using live telemetry — deployed on a production MLOps pipeline with sub-5ms inference and a live race dashboard.

## Results

| Metric | PPO Agent | Baseline |
|--------|-----------|----------|
| Mean Final Position | **P7.8** | P13.5 |
| Positions Gained | **+5.7** | — |
| Mean Pit Stops | 1.3 | 17.0 |
| Mean Reward | -13.7 | -281.3 |
| Reward Improvement | **+267.6** | — |
| p95 Inference Latency | **4.67ms** | — |

Trained on **45,623 laps** across **42 Grand Prix** (2022–2023 seasons), **25 drivers**.

## Dashboard

![BoxBox Grafana Dashboard](assets/dashboard.png)

## Architecture
```
FastF1 / OpenF1 ──→ Airflow DAG ──→ PostgreSQL
                                         │
                                   RL Environment (Gym)
                                         │
                                   PPO Agent (PyTorch)
                                         │
                                   gRPC Inference Server
                                         │
                                  Flask + WebSocket
                                         │
                                  Grafana Dashboard
                                         │
                                  Prometheus Monitoring
```
## Live Demo

**Interactive demo deployed on Azure Container Apps:**

🔗 [https://boxbox-demo.whitesea-10ec1b74.eastus.azurecontainerapps.io](https://boxbox-demo.whitesea-10ec1b74.eastus.azurecontainerapps.io)
<img width="1918" height="833" alt="Screenshot 2026-04-04 184734" src="https://github.com/user-attachments/assets/d6ed26ed-cc52-408e-bb83-2d921b4f7a1a" />


Adjust race state parameters (lap progress, tire compound, degradation, position, gaps, safety car) and watch the PPO agent recommend pit strategy in real time. Try the preset F1 scenarios (Bahrain High Degradation, Silverstone Safety Car) to see the model react to different race situations.

> Note: First load may take ~60 seconds (cold start from scale-to-zero).
## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Data Source | FastF1 | Free, rich telemetry since 2018 |
| Orchestration | Apache Airflow | Automated ingestion after each race |
| Database | PostgreSQL | Relational telemetry with foreign keys |
| RL Environment | Custom Gymnasium | Lap-by-lap race simulation from real data |
| RL Agent | PPO (Stable Baselines3) | Stable training on noisy sequential decisions |
| Inference | gRPC | Binary serialization, sub-5ms latency |
| Backend | Flask + Flask-SocketIO | REST API + real-time WebSocket streaming |
| Monitoring | Prometheus + Grafana | Latency, throughput, action distribution |
| Containers | Docker | Reproducible builds |
| Orchestration | Kubernetes (AKS) | Production deployment with autoscaling |
| Auth | JWT | Stateless API authentication |

## RL Design

**State Space (9 features, normalized to [0,1]):**
Lap progress, tire compound, tire life, degradation rate, position, gap ahead, gap behind, safety car flag, track temperature.

**Action Space (4 discrete actions):**
Stay out, pit for soft tires, pit for medium tires, pit for hard tires.

**Reward Function (6 components):**
Position change penalty, tire failure punishment, smart pit timing reward (safety car bonus), compound choice reward (match tire to remaining laps), staying out reward (healthy tires), excessive pitting penalty.

**Key insight:** No single feature or reward component is sufficient. The agent learns conditional tradeoffs — "pit when degradation is high AND gap ahead is large AND remaining laps justify fresh tires." This interaction between features is why RL outperforms the rule-based baseline.

## Training Curve
```
Step 0:       reward = -745  (random chaos)
Step 25k:     reward = -69   (learned to stop excessive pitting)
Step 50k:     reward = -32   (learning pit timing)
Step 75k:     reward = +12   (first positive — beating baseline)
Step 100k:    reward = -6    (stabilizing)
Step 500k:    reward = -5    (converged)
```

## Project Structure
```
boxbox/
├── data_pipeline/          # FastF1 ingestion, Airflow DAGs, DB models
│   ├── models.py           # SQLAlchemy schema (5 tables)
│   ├── ingest.py           # FastF1 → PostgreSQL pipeline
│   └── dags/               # Airflow DAG definitions
├── rl_environment/         # Custom Gym environment
│   ├── race_env.py         # F1RaceEnv — 9D state, 4 actions, 6-part reward
│   └── baseline_agent.py   # Fixed-window strategy for comparison
├── inference/              # gRPC model serving
│   ├── strategy.proto      # Service contract
│   └── server.py           # PPO inference + Prometheus metrics
├── backend/                # User-facing API
│   └── app.py              # Flask REST + WebSocket streaming
├── dashboard/              # Monitoring
│   ├── docker-compose.yml  # Prometheus + Grafana
│   └── prometheus.yml      # Scrape config
├── deployment/
│   ├── docker/             # Dockerfiles (inference, backend, pipeline)
│   └── k8s/                # Kubernetes manifests (6 files)
├── scripts/                # Training, evaluation, utilities
│   ├── train.py            # PPO training with SB3
│   ├── evaluate.py         # PPO vs baseline comparison
│   └── load_test.py        # Traffic generator for dashboard
└── configs/
    └── settings.py         # Centralized configuration
```

## Quick Start
```bash
# 1. Start PostgreSQL
docker run --name boxbox-postgres -e POSTGRES_USER=boxbox -e POSTGRES_PASSWORD=boxbox_dev -e POSTGRES_DB=boxbox -p 5432:5432 -d postgres:16

# 2. Setup environment
python -m venv venv
source venv/bin/activate  # Windows: .\venv\Scripts\activate
pip install -r requirements.txt

# 3. Initialize database
python scripts/init_db.py

# 4. Ingest race data
python data_pipeline/ingest.py --year 2023
python data_pipeline/ingest.py --year 2022

# 5. Train the agent
python scripts/train.py

# 6. Evaluate
python scripts/evaluate.py

# 7. Start inference server
python inference/server.py

# 8. Start API
python backend/app.py

# 9. Launch monitoring
cd dashboard && docker-compose up -d
```

## Baseline Comparison

The baseline agent uses a fixed two-stop strategy (pit at 35% and 70% race progress) with emergency logic for tire failure. PPO gains **5.7 positions on average** over this baseline across 50 evaluation episodes, demonstrating that learned strategy significantly outperforms hand-coded rules.

## Known Limitations & Future Work

- **Model calibration:** PPO over-converges on STAY_OUT with high confidence. Increasing entropy coefficient during training would improve action diversity.
- **Simplified environment:** 9 features vs hundreds in real F1 strategy. Future work: add circuit identity, fuel load, competitor strategy modeling.
- **Dry race bias:** Training data is predominantly dry conditions. Wet weather strategy requires more data and intermediate/wet tire modeling.
- **Single-season dominance:** 2023 was Verstappen-dominant. Added 2022 data to balance, but more seasons would improve generalization.

## License

MIT
