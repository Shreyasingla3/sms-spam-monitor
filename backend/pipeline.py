"""Live pipeline: producer thread -> queue -> filter -> clean + model -> 10 s windows."""
import heapq
import queue
import random
import re
import threading
import time
from collections import OrderedDict, deque

import numpy as np

RATE, WINDOW = 5, 10      # messages per second, window length in seconds
BURST = (30, 40)          # simulated spam attack, to exercise the alert
ADULT = re.compile(r"sex|gay|dogging|cock|fuck|shit|bitch|dick|porn|xxx|horny|naked|nude|babe|girls|"
                   r"dating|kiss|flirt|adult|18\+|fancy|slut|puss|boob|lover", re.I)  # display only


class Pipeline:
    def __init__(self, model, test):
        self.model, self.test = model, test
        self.spam = test[test.y == 1]
        self.q = queue.Queue(maxsize=1000)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.start_time = time.time()
        self.stats = dict(done=0, right=0, blank=0, dup=0, late=0)
        self.infer, self.e2e = deque(maxlen=5000), deque(maxlen=5000)
        self.recent = deque(maxlen=10)
        self.windows = OrderedDict()
        self.seen, self.seen_order = set(), deque()
        self.newest = 0.0

    def start(self):
        self.model.predict_proba(["warm up"])
        for target in (self._producer, self._consumer):
            threading.Thread(target=target, daemon=True).start()
        return self

    def stop(self):
        self.stop_event.set()

    def predict(self, text):
        t = time.perf_counter()
        p = float(self.model.predict_proba([text])[0, 1])
        return p, (time.perf_counter() - t) * 1000

    def _producer(self):
        """Replays test messages with network delay, blanks and repeat deliveries."""
        rng, heap, i, nxt = random.Random(1), [], 0, time.time()
        order = list(range(len(self.test)))
        rng.shuffle(order)
        while not self.stop_event.is_set():
            now = time.time()
            if now >= nxt:
                r = self.test.iloc[order[i % len(order)]]
                if BURST[0] <= now - self.start_time < BURST[1] and rng.random() < .6:
                    r = self.spam.iloc[i % len(self.spam)]
                ev = dict(id=i, text="" if rng.random() < .03 else r.text,
                          y=int(r.y), event_time=now)
                heapq.heappush(heap, (now + rng.uniform(.005, .3), i, 0, ev))
                if rng.random() < .03:
                    heapq.heappush(heap, (now + rng.uniform(.3, .6), i, 1, ev))
                i += 1
                nxt += 1 / RATE
            while heap and heap[0][0] <= now:
                self.q.put(heapq.heappop(heap)[3])
            time.sleep(.005)

    def _consumer(self):
        while not self.stop_event.is_set():
            try:
                ev = self.q.get(timeout=.2)
            except queue.Empty:
                continue
            self._process(ev)

    def _process(self, ev):
        with self.lock:
            if ev["id"] in self.seen:
                self.stats["dup"] += 1
                return
            self.seen.add(ev["id"])
            self.seen_order.append(ev["id"])
            if len(self.seen_order) > 10000:          # keep memory bounded
                self.seen.discard(self.seen_order.popleft())
            if not ev["text"].strip():
                self.stats["blank"] += 1
                return
        p, ms = self.predict(ev["text"])
        pred = int(p >= .5)
        with self.lock:
            self.stats["done"] += 1
            self.stats["right"] += pred == ev["y"]
            self.stats["late"] += ev["event_time"] < self.newest
            self.newest = max(self.newest, ev["event_time"])
            self.infer.append(ms)
            self.e2e.append((time.time() - ev["event_time"]) * 1000)
            k = int((ev["event_time"] - self.start_time) // WINDOW)   # EVENT time
            self.windows.setdefault(k, [0, 0])[pred] += 1
            while len(self.windows) > 12:
                self.windows.popitem(last=False)
            shown = "[adult content hidden]" if ADULT.search(ev["text"]) else ev["text"][:110]
            self.recent.appendleft({"Message": shown, "P(spam)": round(p, 3),
                                    "Predicted": "spam" if pred else "ham",
                                    "Actual": "spam" if ev["y"] else "ham", "ms": round(ms, 2)})

    def state(self):
        """Thread-safe snapshot for the frontend."""
        def pct(d, k):
            return float(np.percentile(d, k)) if d else 0.0

        with self.lock:
            return dict(self.stats, queue=self.q.qsize(),
                        infer=(pct(self.infer, 50), pct(self.infer, 95)),
                        e2e=(pct(self.e2e, 50), pct(self.e2e, 95)),
                        windows=[[k * WINDOW, *v] for k, v in sorted(self.windows.items())],
                        recent=list(self.recent))
