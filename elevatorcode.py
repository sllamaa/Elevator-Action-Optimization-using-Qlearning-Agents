import numpy as np
import random
import tkinter as tk
from tkinter import messagebox

# --- FINAL PERFORMANCE HYPERPARAMETERS ---
ALPHA = 0.15           # Slower, stable learning to prevent degradation
GAMMA = 0.98           # Focus on long-term efficiency
INITIAL_EPSILON = 0.4 
MIN_EPSILON = 0.01
DECAY_RATE = 0.97
OPTIMISTIC_Q = 50.0    # Forces the agent to explore all floor/action pairs

ACTIONS = ["UP", "DOWN", "IDLE", "OPEN"]

class Passenger:
    def __init__(self, origin, num_floors, is_priority=False, arrival_time=0):
        self.origin = origin
        self.destination = random.choice([f for f in range(num_floors) if f != origin])
        self.is_priority = is_priority
        self.arrival_time = arrival_time
        self.wait_time = 0

class ElevatorEnv:
    def __init__(self, num_floors, capacity, traffic_schedule):
        self.num_floors = num_floors
        self.capacity = capacity
        self.current_floor = 0
        self.waiting_passengers = [[] for _ in range(num_floors)]
        self.onboard_passengers = []
        self.completed_total = 0
        self.traffic_schedule = traffic_schedule
        self.prio_waits = []
        self.reg_waits = []

    def get_state(self):
        # Concise state: Floor + requests relative to current position
        has_above = 1 if (any(self.waiting_passengers[self.current_floor+1:]) or 
                          any(p.destination > self.current_floor for p in self.onboard_passengers)) else 0
        has_below = 1 if (any(self.waiting_passengers[:self.current_floor]) or 
                          any(p.destination < self.current_floor for p in self.onboard_passengers)) else 0
        can_open = 1 if (any(p.destination == self.current_floor for p in self.onboard_passengers) or 
                         (self.waiting_passengers[self.current_floor] and len(self.onboard_passengers) < self.capacity)) else 0
        return (self.current_floor, has_above, has_below, can_open)

    def step(self, action_idx, current_step):
        action = ACTIONS[action_idx]
        reward = 0
        
        # New passengers arrive
        if current_step in self.traffic_schedule:
            for p in self.traffic_schedule[current_step]:
                self.waiting_passengers[p.origin].append(p)

        # Track and penalize waiting
        total_building_wait = 0
        for floor in self.waiting_passengers:
            for p in floor:
                p.wait_time += 1
                total_building_wait += 2 if p.is_priority else 1

        if action == "UP":
            if self.current_floor < self.num_floors - 1: self.current_floor += 1
            else: reward -= 40 # Hit ceiling
        elif action == "DOWN":
            if self.current_floor > 0: self.current_floor -= 1
            else: reward -= 40 # Hit floor
        elif action == "IDLE":
            reward -= 20 # Discourage standing still
        elif action == "OPEN":
            served_count = 0
            # Drop off
            rem = []
            for p in self.onboard_passengers:
                if p.destination == self.current_floor:
                    self.completed_total += 1
                    served_count += 1
                    # Efficiency bonus: delivery reward decreases if they waited too long
                    bonus = max(20, 200 - p.wait_time)
                    reward += bonus * (2.5 if p.is_priority else 1.0)
                else: rem.append(p)
            self.onboard_passengers = rem
            
            # Pick up
            while self.waiting_passengers[self.current_floor] and len(self.onboard_passengers) < self.capacity:
                p = self.waiting_passengers[self.current_floor].pop(0)
                # Store wait time stats at moment of pickup
                if p.is_priority: self.prio_waits.append(p.wait_time)
                else: self.reg_waits.append(p.wait_time)
                self.onboard_passengers.append(p)
                reward += 30
            
            if served_count == 0 and not self.onboard_passengers:
                reward -= 50 # Opened door for no reason

        # Final reward balances delivery against current building congestion
        return self.get_state(), reward - (total_building_wait * 0.1)

class DynamicApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Elevator Master: AI vs SCAN Dashboard")
        self.q_table = {} 
        self.epsilon = INITIAL_EPSILON
        self.run_count = 0
        self.auto_mode = False
        self.total_rl_served = 0
        self.total_scan_served = 0

        # UI Layout - Sidebar
        sidebar = tk.Frame(root, width=320, bg="#2c3e50")
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(sidebar, text="DASHBOARD", fg="white", bg="#2c3e50", font=("Arial", 16, "bold")).pack(pady=15)
        
        # RL Stats Panel
        rl_box = tk.LabelFrame(sidebar, text="RL AGENT (ORANGE)", bg="#34495e", fg="#e67e22", padx=10, pady=10)
        rl_box.pack(fill="x", padx=10, pady=5)
        self.rl_last_lbl = tk.Label(rl_box, text="Served (Last): 0", bg="#34495e", fg="white"); self.rl_last_lbl.pack(anchor="w")
        self.rl_prio_lbl = tk.Label(rl_box, text="Prio Wait: 0.0", bg="#34495e", fg="#f1c40f"); self.rl_prio_lbl.pack(anchor="w")
        self.rl_total_lbl = tk.Label(rl_box, text="Total Served: 0", bg="#34495e", fg="#34e7e4", font=("Arial", 9, "bold")); self.rl_total_lbl.pack(anchor="w")

        # SCAN Stats Panel
        scan_box = tk.LabelFrame(sidebar, text="SCAN/LOOK (BLUE)", bg="#34495e", fg="#3498db", padx=10, pady=10)
        scan_box.pack(fill="x", padx=10, pady=5)
        self.scan_last_lbl = tk.Label(scan_box, text="Served (Last): 0", bg="#34495e", fg="white"); self.scan_last_lbl.pack(anchor="w")
        self.scan_prio_lbl = tk.Label(scan_box, text="Prio Wait: 0.0", bg="#34495e", fg="#f1c40f"); self.scan_prio_lbl.pack(anchor="w")
        self.scan_total_lbl = tk.Label(scan_box, text="Total Served: 0", bg="#34495e", fg="#34e7e4", font=("Arial", 9, "bold")); self.scan_total_lbl.pack(anchor="w")

        self.run_lbl = tk.Label(sidebar, text="Run Count: 0", bg="#2c3e50", fg="#bdc3c7"); self.run_lbl.pack(pady=10)
        
        self.btn_auto = tk.Button(sidebar, text="START TRAINING", command=self.toggle_auto, bg="#27ae60", fg="white", font=("Arial", 12, "bold"))
        self.btn_auto.pack(pady=20, padx=10, fill=tk.X)

        self.canvas = tk.Canvas(root, width=450, height=650, bg="#ecf0f1")
        self.canvas.pack(side=tk.RIGHT)

    def toggle_auto(self):
        self.auto_mode = not self.auto_mode
        if self.auto_mode:
            self.btn_auto.config(text="STOP SESSION", bg="#c0392b")
            self.start_cycle()
        else:
            self.btn_auto.config(text="START TRAINING", bg="#27ae60")

    def start_cycle(self):
        if not self.auto_mode: return
        self.run_count += 1
        self.run_lbl.config(text=f"Run Count: {self.run_count}")
        
        # Create identical traffic for both agents to ensure fair comparison
        traffic = {}
        for t in range(400):
            if random.random() < 0.35:
                p = Passenger(random.randint(0, 14), 15, random.random() < 0.2, t)
                traffic.setdefault(t, []).append(p)
        
        self.synced_traffic = traffic
        self.is_agent_mode = True
        self.current_step = 0
        self.env = ElevatorEnv(15, 4, self.synced_traffic)
        self.run_loop()

    def run_loop(self):
        if not self.auto_mode: return
        
        # End of a 400-step episode
        if self.current_step >= 400:
            served = self.env.completed_total
            avg_prio = np.mean(self.env.prio_waits) if self.env.prio_waits else 0
            
            if self.is_agent_mode:
                self.total_rl_served += served
                self.rl_last_lbl.config(text=f"Served (Last): {served}")
                self.rl_prio_lbl.config(text=f"Prio Wait: {avg_prio:.2f}")
                self.rl_total_lbl.config(text=f"Total Served: {self.total_rl_served}")
                
                # Switch to SCAN mode for the same traffic
                self.is_agent_mode = False
                self.current_step = 0
                self.env = ElevatorEnv(15, 4, self.synced_traffic)
                self.run_loop()
            else:
                self.total_scan_served += served
                self.scan_last_lbl.config(text=f"Served (Last): {served}")
                self.scan_prio_lbl.config(text=f"Prio Wait: {avg_prio:.2f}")
                self.scan_total_lbl.config(text=f"Total Served: {self.total_scan_served}")
                
                # Decay exploration and restart cycle
                if self.epsilon > MIN_EPSILON: self.epsilon *= DECAY_RATE
                self.start_cycle()
            return

        state = self.env.get_state()
        if self.is_agent_mode:
            # RL Agent Decision (Q-Learning)
            if random.random() < self.epsilon: 
                action = random.randint(0, 3)
            else: 
                action = max(range(4), key=lambda a: self.q_table.get((state, a), OPTIMISTIC_Q))
            
            next_state, reward = self.env.step(action, self.current_step)
            
            # Bellman Equation Update
            old_q = self.q_table.get((state, action), OPTIMISTIC_Q)
            next_max = max([self.q_table.get((next_state, a), OPTIMISTIC_Q) for a in range(4)])
            self.q_table[(state, action)] = old_q + ALPHA * (reward + GAMMA * next_max - old_q)
        else:
            # SCAN Algorithm Logic
            action = self.get_scan_action(self.env)
            self.env.step(action, self.current_step)

        self.current_step += 1
        self.render_canvas()
        self.root.after(2, self.run_loop)

    def get_scan_action(self, env):
        curr = env.current_floor
        # Rule 1: Always open if someone needs to get off or can get on
        if any(p.destination == curr for p in env.onboard_passengers) or \
           (env.waiting_passengers[curr] and len(env.onboard_passengers) < env.capacity):
            return 3 # OPEN
        
        # Rule 2: Move toward requests
        has_above = any(env.waiting_passengers[curr+1:]) or any(p.destination > curr for p in env.onboard_passengers)
        return 0 if has_above else 1 # UP or DOWN

    def render_canvas(self):
        self.canvas.delete("all")
        h = 600 // 15
        for i in range(15):
            y = 620 - (i * h)
            self.canvas.create_line(50, y, 400, y, fill="#dcdde1")
            # Draw passengers waiting on floor
            for idx, p in enumerate(self.env.waiting_passengers[i]):
                color = "#f1c40f" if p.is_priority else "#3498db"
                self.canvas.create_oval(60+(idx*12), y-12, 70+(idx*12), y-2, fill=color, outline="white")
        
        # Draw Elevator
        ey = 620 - (self.env.current_floor * h)
        color = "#e67e22" if self.is_agent_mode else "#3498db"
        self.canvas.create_rectangle(180, ey-h+5, 260, ey-5, fill=color, outline="#2c3e50", width=2)
        # Onboard passengers count
        self.canvas.create_text(220, ey-(h/2), text=f"[{len(self.env.onboard_passengers)}]", fill="white", font=("Arial", 10, "bold"))

if __name__ == "__main__":
    root = tk.Tk()
    app = DynamicApp(root)
    root.mainloop()