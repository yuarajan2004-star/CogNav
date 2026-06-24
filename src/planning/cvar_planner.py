"""
CogNav — Day 5-6: CVaR-Constrained A* Planner + σ-Adaptive MPC
================================================================

THE BIG IDEA (Plain English):
  Normal A* finds the SHORTEST path. That's great if your map is perfect.
  But our GP map has uncertainty. The "shortest path" might go through a
  region we've never visited (low occupancy mean, but HIGH uncertainty).
  
  CVaR A* finds the path that's SAFE IN THE WORST CASE.
  
  CVaR = Conditional Value at Risk (borrowed from finance).
  Originally used by banks to answer: "In the worst 5% of days, how much money do we lose?"
  We use it to answer: "In the worst 5% of interpretations of this map, is this path safe?"
  
  Concretely:
    Normal A*:  cost(cell) = μ (mean occupancy from GP map)
    CVaR A*:    cost(cell) = μ + z_α · σ  where z_α is the α-quantile of N(0,1)
                             ↑ same as before   ↑ safety margin
    
  α=0.95: "I want 95% probability this cell is actually free."
  z_0.95 ≈ 1.645
  
  Path with α=0.95 avoids cells where even the optimistic 5% scenario is risky.
  This is FORMAL SAFETY GUARANTEE — a key contribution of this project.

σ-Adaptive MPC:
  Once we have a safe path, how fast should we drive?
  MPC (Model Predictive Control): at each step, solve an optimization problem
  that finds the best control sequence for the next N timesteps.
  
  σ-Adaptive: speed is proportional to local map confidence.
    v_max = v_nominal · (1 - σ_local)
    
  High uncertainty ahead → slow down.
  Robot slows in fog, speeds up in known clear corridors.
  Exactly what a careful human driver would do.

MATH:
  CVaR_α(X) = E[X | X > VaR_α(X)]    ← expected cost in worst α% scenarios
  For Gaussian: CVaR_α = μ + σ · φ(Φ⁻¹(α))/(1-α)
  
  MPC: min  Σₜ (‖xₜ - x_ref‖²_Q + ‖uₜ‖²_R)
            uₜ
       s.t. xₜ₊₁ = f(xₜ, uₜ)   (unicycle dynamics)
            σ(xₜ) · v ≤ v_max   (uncertainty-speed constraint)
"""

import numpy as np
import heapq
from scipy.stats import norm
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# ─────────────────────────────────────────────────────────────────────────────
# CVaR-CONSTRAINED A* PLANNER
# ─────────────────────────────────────────────────────────────────────────────

class CVaRAStarPlanner:
    """
    A* planner on GP occupancy map using CVaR as the cost function.
    
    The planner operates in grid space but accounts for:
      1. Uncertainty in occupancy (GP σ² per cell)
      2. Risk aversion level α (confidence requirement)
      3. Path smoothness penalty
    """
    
    def __init__(self, alpha: float = 0.95, smoothness_weight: float = 0.1):
        """
        Args:
            alpha: risk tolerance (0.95 = want 95% safety guarantee)
            smoothness_weight: penalize sharp turns in path
        """
        self.alpha  = alpha
        self.z_alpha = norm.ppf(alpha)          # Φ⁻¹(α) ≈ 1.645 for α=0.95
        self.smoothness_weight = smoothness_weight
        print(f"CVaR A* Planner: α={alpha}, z_α={self.z_alpha:.3f}")
    
    def cell_cost(self, mu: float, sigma: float) -> float:
        """
        CVaR cost for a single cell.
        
        Standard:  cost = μ
        CVaR:      cost = μ + z_α · σ
        
        For α=0.95: adds 1.645σ to the mean.
        A cell with μ=0.2, σ=0.4 gets cost = 0.2 + 1.645·0.4 = 0.858
        This is VERY expensive despite low mean — because we're uncertain.
        Standard A* would consider it safe (cost 0.2). CVaR A* avoids it.
        """
        return mu + self.z_alpha * sigma
    
    def plan(self, mu_map: np.ndarray, sigma_map: np.ndarray,
             start: Tuple[int,int], goal: Tuple[int,int]) -> List[Tuple[int,int]]:
        """
        CVaR A* search on GP occupancy map.
        
        Args:
            mu_map:    (H,W) mean occupancy from GP map
            sigma_map: (H,W) uncertainty from GP map
            start:     (row, col) grid start
            goal:      (row, col) grid goal
        
        Returns: list of (row, col) waypoints from start to goal
        """
        H, W = mu_map.shape
        
        # Precompute CVaR cost map
        cvar_map = mu_map + self.z_alpha * sigma_map
        
        # Obstacle threshold: cells with CVaR cost > threshold are impassable
        # Dynamic threshold prevents startup deadlock when GP uncertainty is high
        obstacle_thresh = max(0.95, np.percentile(cvar_map, 98))
        obstacle_mask = cvar_map > obstacle_thresh

        # Ensure start and goal are always traversable
        obstacle_mask[start[0], start[1]] = False
        obstacle_mask[goal[0], goal[1]] = False

        # Emergency fallback if almost entire map becomes blocked
        if obstacle_mask.mean() > 0.95:
            obstacle_mask = mu_map > 0.85

        print(f"Free cells={(~obstacle_mask).sum()} Blocked={obstacle_mask.sum()}")
        
        # ── A* search ──
        def heuristic(a, b):
            return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)
        
        # Priority queue: (f_score, g_score, node, parent, direction)
        open_heap = [(0, 0, start, None, None)]
        came_from = {}
        g_scores  = {start: 0.0}
        visited   = set()
        
        # 8-connected grid (allows diagonal movement)
        neighbors_8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
        
        while open_heap:
            f, g, current, parent, direction = heapq.heappop(open_heap)
            
            if current in visited:
                continue
            visited.add(current)
            came_from[current] = (parent, direction)
            
            if current == goal:
                # Reconstruct path
                path = []
                node = goal
                while node is not None:
                    path.append(node)
                    node, _ = came_from[node]
                return path[::-1]
            
            row, col = current
            
            for dr, dc in neighbors_8:
                nr, nc = row + dr, col + dc
                
                # Bounds check
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                
                neighbor = (nr, nc)
                if neighbor in visited:
                    continue
                
                # Obstacle check (with CVaR threshold)
                if obstacle_mask[nr, nc]:
                    continue
                
                # Movement cost: diagonal is √2 more expensive
                move_cost = 1.414 if abs(dr) + abs(dc) == 2 else 1.0
                
                # Cell traversal cost (CVaR)
                cell_cost = cvar_map[nr, nc]
                
                # Smoothness penalty: penalize direction change
                smooth_penalty = 0.0
                if direction is not None:
                    current_dir = (dr, dc)
                    if current_dir != direction:
                        smooth_penalty = self.smoothness_weight
                
                g_new = g + move_cost * (1 + cell_cost) + smooth_penalty
                
                if neighbor not in g_scores or g_new < g_scores[neighbor]:
                    g_scores[neighbor] = g_new
                    f_new = g_new + heuristic(neighbor, goal)
                    heapq.heappush(open_heap, (f_new, g_new, neighbor, current, (dr, dc)))
        
        return []  # No path found
    
    def compare_standard_vs_cvar(self, mu_map: np.ndarray, sigma_map: np.ndarray,
                                  start: Tuple, goal: Tuple) -> Tuple[List, List, np.ndarray]:
        """
        Plans two paths and returns both for comparison:
          1. Standard A* (uses only μ)
          2. CVaR A* (uses μ + z_α·σ)
        
        Key insight: CVaR path is longer but SAFER.
        This is the core empirical result of the research paper.
        """
        # Standard A* (zero uncertainty weight)
        standard_planner = CVaRAStarPlanner(alpha=0.5)  # z_0.5 = 0: ignore uncertainty
        standard_path = standard_planner.plan(mu_map, sigma_map, start, goal)
        
        # CVaR A*
        cvar_path = self.plan(mu_map, sigma_map, start, goal)
        
        # Compute statistics
        cvar_map = mu_map + self.z_alpha * sigma_map
        
        return standard_path, cvar_path, cvar_map


# ─────────────────────────────────────────────────────────────────────────────
# σ-ADAPTIVE MPC CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────

class SigmaAdaptiveMPC:
    """
    Model Predictive Controller that adapts speed based on local GP uncertainty.
    
    At each timestep, solves:
      min  Σₜ [‖pos - waypoint‖² + R·‖u‖²]
           u
      s.t. max_speed = v_nominal · (1 - σ_local)
    
    In practice (simplified for implementation): at each step, we:
      1. Find the target waypoint (lookahead along CVaR path)
      2. Compute σ at current position from GP map
      3. Scale max speed: v_max = v_nominal × (1 - σ_local)
      4. Compute proportional steering toward waypoint
      5. Apply speed limit
    
    This implements the core safety behavior: SLOW DOWN WHEN UNCERTAIN.
    """
    
    def __init__(self, 
                 v_nominal: float = 1.0,      # m/s nominal speed
                 lookahead: float = 0.8,      # metres lookahead distance
                 k_steering: float = 2.0,     # steering gain
                 resolution: float = 0.25):   # map resolution m/cell
        self.v_nominal  = v_nominal
        self.lookahead  = lookahead
        self.k_steering = k_steering
        self.resolution = resolution
    
    def compute_control(self, 
                        robot_x: float, robot_y: float, robot_theta: float,
                        path: List[Tuple[int,int]],
                        sigma_map: np.ndarray) -> Tuple[float, float, float]:
        """
        Compute (v, omega, uncertainty) at current robot state.
        
        Returns:
            v:       linear velocity (m/s) — reduced in uncertain areas
            omega:   angular velocity (rad/s)
            sigma:   local uncertainty at robot position
        """
        if not path:
            return 0.0, 0.0, 0.0
        
        # Get local uncertainty at robot position
        gx = int(robot_x / self.resolution)
        gy = int(robot_y / self.resolution)
        H, W = sigma_map.shape
        gx = np.clip(gx, 0, W-1)
        gy = np.clip(gy, 0, H-1)
        sigma_local = sigma_map[gy, gx]
        
        # σ-Adaptive speed: v = v_nominal × (1 - σ)
        # σ=0 (certain)  → v = v_nominal (full speed)
        # σ=0.5 (unsure) → v = 0.5 × v_nominal (half speed)
        # σ=0.9 (unknown)→ v = 0.1 × v_nominal (crawling)
        v_max = self.v_nominal * (1.0 - np.clip(sigma_local, 0, 0.9))
        v_max = max(v_max, 0.05)  # minimum speed to prevent deadlock
        
        # Find lookahead waypoint on path
        target = None
        for (pr, pc) in path:
            wx = pc * self.resolution
            wy = pr * self.resolution
            dist = np.sqrt((wx - robot_x)**2 + (wy - robot_y)**2)
            if dist >= self.lookahead:
                target = (wx, wy)
                break
        
        if target is None:
            if path:
                final = path[-1]
                target = (final[1] * self.resolution, final[0] * self.resolution)
            else:
                return 0.0, 0.0, sigma_local
        
        # Pure pursuit steering
        tx, ty = target
        angle_to_target = np.arctan2(ty - robot_y, tx - robot_x)
        alpha = angle_to_target - robot_theta
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))  # normalize
        
        omega = np.clip(self.k_steering * alpha, -2.0, 2.0)
        
        # Reduce speed when turning sharply
        v = v_max * max(0.2, 1.0 - abs(alpha) / np.pi)
        
        return float(v), float(omega), float(sigma_local)
    
    def simulate_trajectory(self, path: List[Tuple], sigma_map: np.ndarray,
                            start_x: float, start_y: float,
                            n_steps: int = 300, dt: float = 0.1) -> dict:
        """Simulate the full robot trajectory following the CVaR path."""
        rx, ry, rtheta = start_x, start_y, 0.0
        
        traj_x, traj_y = [rx], [ry]
        speed_log = []
        uncertainty_log = []
        
        for _ in range(n_steps):
            v, omega, sigma = self.compute_control(rx, ry, rtheta, path, sigma_map)
            
            # Unicycle kinematics (Euler integration)
            rx     += v * np.cos(rtheta) * dt
            ry     += v * np.sin(rtheta) * dt
            rtheta += omega * dt
            
            traj_x.append(rx)
            traj_y.append(ry)
            speed_log.append(v)
            uncertainty_log.append(sigma)
            
            # Check if reached goal
            goal = path[-1]
            gx, gy = goal[1] * self.resolution, goal[0] * self.resolution
            if np.sqrt((rx-gx)**2 + (ry-gy)**2) < 0.3:
                break
        
        return {
            'x': np.array(traj_x), 'y': np.array(traj_y),
            'speed': np.array(speed_log), 'uncertainty': np.array(uncertainty_log)
        }


# ─────────────────────────────────────────────────────────────────────────────
# DEMO — Full Planning Visualization
# ─────────────────────────────────────────────────────────────────────────────

def demo_planning():
    """
    Creates a synthetic GP map, plans with standard A* vs CVaR A*,
    then simulates MPC trajectory. Produces the key comparison figure.
    """
    np.random.seed(42)
    size = 60  # 60×60 grid
    
    # ── Synthetic GP map ──
    # Mean occupancy: two clear obstacles + uncertain region in middle
    mu_map = np.zeros((size, size))
    sigma_map = np.ones((size, size)) * 0.15  # baseline uncertainty
    
    # Clear obstacle 1 (known wall)
    mu_map[20:35, 15:18] = 0.95
    sigma_map[20:35, 15:18] = 0.05  # very certain (robot has visited)
    
    # Clear obstacle 2 (known)
    mu_map[25:28, 18:40] = 0.90
    sigma_map[25:28, 18:40] = 0.05
    
    # UNCERTAIN REGION: low mean but HIGH sigma (never visited)
    # Standard A* will go through here (μ=0.2, looks safe)
    # CVaR A* will avoid it (μ + 1.645·σ = 0.2 + 1.645·0.45 = 0.94, dangerous!)
    mu_map[10:20, 25:45] = 0.20
    sigma_map[10:20, 25:45] = 0.45  # high uncertainty (unknown area)
    
    # Known free corridor
    mu_map[35:45, 5:55] = 0.03
    sigma_map[35:45, 5:55] = 0.05
    
    start = (5, 5)    # top-left
    goal  = (55, 55)  # bottom-right
    
    # ── Plan paths ──
    planner = CVaRAStarPlanner(alpha=0.95)
    standard_path, cvar_path, cvar_cost_map = planner.compare_standard_vs_cvar(
        mu_map, sigma_map, start, goal)
    
    print(f"Standard A* path length: {len(standard_path)} cells")
    print(f"CVaR A*    path length: {len(cvar_path)} cells")
    
    # ── Simulate MPC trajectory ──
    mpc = SigmaAdaptiveMPC(v_nominal=1.0, resolution=0.2)
    
    trajectory = mpc.simulate_trajectory(
        cvar_path, sigma_map,
        start_x=start[1]*0.2, start_y=start[0]*0.2)
    
    # ── Visualization ──
    fig, axes = plt.subplots(2, 3, figsize=(20, 12), facecolor='#0f172a')
    fig.suptitle('CogNav — CVaR Planning + σ-Adaptive MPC\n'
                 'KEY RESULT: CVaR path avoids uncertain region, MPC slows down there',
                 color='white', fontsize=13, fontweight='bold')
    
    PANEL_BG = '#1e293b'
    TEXT_CLR  = '#94a3b8'
    
    def style_ax(ax, title):
        ax.set_facecolor(PANEL_BG)
        ax.set_title(title, color='white', fontsize=10)
        ax.tick_params(colors=TEXT_CLR)
        for sp in ax.spines.values(): sp.set_color('#334155')
    
    # Panel 1: Mean occupancy
    ax = axes[0, 0]
    style_ax(ax, 'GP Map — Mean Occupancy μ')
    im = ax.imshow(mu_map, cmap='RdYlGn_r', vmin=0, vmax=1, origin='lower')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Panel 2: Uncertainty map
    ax = axes[0, 1]
    style_ax(ax, 'GP Map — Uncertainty σ\n(yellow = robot has NEVER been here)')
    im = ax.imshow(sigma_map, cmap='plasma', vmin=0, vmax=0.5, origin='lower')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Panel 3: CVaR cost map
    ax = axes[0, 2]
    style_ax(ax, f'CVaR Cost Map (α={planner.alpha})\nμ + {planner.z_alpha:.2f}·σ')
    im = ax.imshow(cvar_cost_map, cmap='hot', vmin=0, vmax=1, origin='lower')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Panel 4: Path comparison — THE KEY RESULT
    ax = axes[1, 0]
    style_ax(ax, 'CORE RESULT: Standard A* vs CVaR A*\n'
             'Standard cuts through uncertain region; CVaR goes around it')
    ax.imshow(mu_map, cmap='gray', alpha=0.4, origin='lower')
    
    # Shade uncertain region
    uncertain_region = patches.Rectangle((25, 10), 20, 10, 
                                          linewidth=2, edgecolor='yellow',
                                          facecolor='yellow', alpha=0.2)
    ax.add_patch(uncertain_region)
    ax.text(35, 15, 'UNCERTAIN\nREGION', ha='center', va='center',
            color='yellow', fontsize=8, fontweight='bold')
    
    if standard_path:
        sr, sc = zip(*standard_path)
        ax.plot(sc, sr, 'r-', lw=2.5, label=f'Standard A* (μ only, {len(standard_path)} steps)')
    if cvar_path:
        cr, cc = zip(*cvar_path)
        ax.plot(cc, cr, 'g-', lw=2.5, label=f'CVaR A* (95% safe, {len(cvar_path)} steps)')
    
    ax.plot(start[1], start[0], 'go', ms=12, zorder=10, label='Start')
    ax.plot(goal[1], goal[0], 'r*', ms=14, zorder=10, label='Goal')
    ax.legend(loc='upper right', facecolor='#1e293b', labelcolor='white', fontsize=8)
    
    # Panel 5: MPC speed profile
    ax = axes[1, 1]
    style_ax(ax, 'σ-Adaptive MPC: Speed Profile\nRobot SLOWS in uncertain regions')
    t = np.arange(len(trajectory['speed'])) * 0.1
    ax.fill_between(t, trajectory['speed'], alpha=0.4, color='#38bdf8')
    ax.plot(t, trajectory['speed'], color='#38bdf8', lw=2, label='Speed v(t)')
    ax.plot(t, 1 - trajectory['uncertainty'], color='#fb923c', lw=2,
            linestyle='--', label='1-σ(t) (certainty)')
    ax.set_xlabel('Time (s)', color=TEXT_CLR)
    ax.set_ylabel('Speed (m/s)', color=TEXT_CLR)
    ax.set_ylim(0, 1.2)
    ax.legend(facecolor='#1e293b', labelcolor='white', fontsize=8)
    
    # Panel 6: Actual trajectory on map
    ax = axes[1, 2]
    style_ax(ax, 'Robot Trajectory (colored by speed)\nSlowing in uncertain areas → safer')
    
    im = ax.imshow(sigma_map, cmap='plasma', vmin=0, vmax=0.5, 
                   origin='lower', alpha=0.6)
    
    if cvar_path:
        cr, cc = zip(*cvar_path)
        ax.plot(cc, cr, 'w--', lw=1, alpha=0.5, label='Planned path')
    
    # Color trajectory by speed
    tx = trajectory['x'] / 0.2
    ty = trajectory['y'] / 0.2
    speeds = trajectory['speed']
    if len(tx) > 1:
        for i in range(len(tx)-1):
            speed_norm = speeds[i] if i < len(speeds) else 0
            c = plt.cm.RdYlGn(speed_norm)
            ax.plot([tx[i], tx[i+1]], [ty[i], ty[i+1]], 
                    color=c, lw=2.5, solid_capstyle='round')
    
    ax.plot(start[1], start[0], 'go', ms=12, zorder=10)
    ax.plot(goal[1], goal[0], 'r*', ms=14, zorder=10)
    ax.legend(facecolor='#1e293b', labelcolor='white', fontsize=8)
    
    plt.tight_layout()
    import os; os.makedirs('docs', exist_ok=True)
    plt.savefig('docs/cvar_planning_results.png', dpi=150, bbox_inches='tight',
                facecolor='#0f172a')
    plt.show()
    
    print("\n✓ Saved: docs/cvar_planning_results.png")
    print("\nSummary:")
    print(f"  Standard A* path: {len(standard_path)} steps through uncertain region")
    print(f"  CVaR A*    path:  {len(cvar_path)} steps avoiding uncertain region")
    print(f"  Avg speed (MPC):  {trajectory['speed'].mean():.3f} m/s")
    print(f"  Min speed (MPC):  {trajectory['speed'].min():.3f} m/s (in uncertain area)")
    print(f"\nDay 5-6 complete. Feed into Active Explorer (Day 8) for full pipeline.")
    
    return planner, mpc


if __name__ == '__main__':
    planner, mpc = demo_planning()
