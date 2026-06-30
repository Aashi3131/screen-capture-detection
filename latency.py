import time
from predict import predict

image = "dataset/real/real_1.jpg"

predict(image)
runs = 100

start = time.perf_counter()
for _ in range(runs):
    predict(image)
end = time.perf_counter()

latency = (end - start) * 1000 / runs
print(f"Average latency: {latency:.2f} ms")