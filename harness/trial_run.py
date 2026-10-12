import sys
import time

import torch
from huggingface_hub import snapshot_download

# Download repository files to local cache
model_dir = snapshot_download("convaiinnovations/laya")
sys.path.append(model_dir)

# Import local implementation files from the repo
from rl_agent_api import RLAgent

agent = RLAgent(model_dir, device="cuda")
# Now call agent.predict(state, questions) as shown in Option 1

print(f"CUDA Device: {torch.cuda.get_device_name(0)}")

# Benchmark payload matching real-world decision formats
state = (
    "Customer ticket #49281: I was double billed for my subscription this month. "
    "I need a refund for the duplicate transaction as soon as possible."
)
questions = {
    "department": {
        "type": "choice",
        "instructions": "Which department should handle this?",
        "criteria": {
            "billing": "invoices, payments, refunds",
            "technical": "bugs, outages, system errors",
            "other": "everything else",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["not urgent", "soon", "blocking"],
    },
    "refund_intent": {
        "type": "noul",
        "instructions": "Does the user ask for a refund?",
    },
}

# Warmup iterations
print("Warming up GPU...")
for _ in range(15):
    _ = agent.system_one(state, questions)
torch.cuda.synchronize()

# Accurate measurement loop
runs = 1
timings = []
print(f"Executing {runs} benchmark iterations...")

for _ in range(runs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    print(agent.system_one(state, questions))

    torch.cuda.synchronize()
    timings.append((time.perf_counter() - t0) * 1000.0)

timings.sort()
median_lat = timings[len(timings) // 2]
mean_lat = sum(timings) / len(timings)
p95_lat = timings[int(len(timings) * 0.95)]

print("\n========== Empirical Laya Benchmark ==========")
print(f"Hardware:       {torch.cuda.get_device_name(0)}")
print(f"Median (P50):   {median_lat:.2f} ms")
print(f"Mean:           {mean_lat:.2f} ms")
print(f"P95:            {p95_lat:.2f} ms")
print(f"Throughput:     {1000.0 / median_lat:.1f} decisions/sec")
print("==============================================")
