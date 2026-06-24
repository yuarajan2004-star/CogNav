"""
CogNav — Day 3-4: Gaussian Process Occupancy Map
==================================================

THE BIG IDEA (Plain English):
  Standard SLAM maps store 0 or 1 per cell: "empty" or "occupied."
  They throw away ALL doubt. A cell you visited once and saw nothing = 0 forever.
  A cell you've never visited = also 0 (default). You can't tell the difference.

  Gaussian Process (GP) Map fixes this:
    Each cell stores a DISTRIBUTION over occupancy probability.
    Specifically: a mean μ and a variance σ² per cell.

    μ(cell) = "best estimate of occupancy"
    σ²(cell) = "how unsure we are"

  Cells you've visited many times → low σ² (confident)
  Cells you've never seen       → high σ² (uncertain, not assumed free)
  Cells near obstacles          → high μ, low σ² (known occupied)

  The magic: GP can PREDICT occupancy of cells it's never seen,
  by interpolating from neighboring cells using a kernel function.
  It's like knowing your neighborhood is full of trees — you'd
  predict the empty lot next door probably has trees too.

MATH (sharp version):
  GP prior: p(f) ~ GP(μ₀, k(x,x'))     ← k = RBF kernel
  
  RBF kernel: k(x,x') = σ²_f · exp(-‖x-x'‖²/2l²)
    σ²_f = signal variance  (how much occupancy varies)
    l    = length scale     (how far influence reaches)
  
  Posterior (after seeing observations y at points X):
    μ* = K*X (KXX + σ²_n I)⁻¹ y
    σ²* = K** - K*X (KXX + σ²_n I)⁻¹ KX*
  
  This is exact Bayesian inference over the map.
  Cost: O(n³) for n observations → we use sparse approximation for speed.
  
  EDL integration: observation weight = 1 - U_EDL (uncertain detections count less)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.spatial.distance import cdist
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
# GAUSSIAN PROCESS OCCUPANCY MAP
# ─────────────────────────────────────────────────────────────────────────────

class GPOccupancyMap:
    """
    2D occupancy map where each cell has a Gaussian belief: (μ, σ²).
    
    Instead of binary cells, we maintain:
      - μ_grid: mean occupancy probability [0,1]
      - σ_grid: uncertainty (std dev) [0,1]
    
    EDL uncertainty from the perception module directly weights
    how much we trust each new sensor observation.
    """
    
    def __init__(self, 
                 map_size: float = 10.0,      # metres × metres
                 resolution: float = 0.2,     # metres per cell
                 length_scale: float = 0.5,   # GP kernel length scale (metres)
                 signal_var: float = 1.0,     # GP signal variance
                 noise_var: float = 0.1):     # observation noise variance
        
        self.map_size   = map_size
        self.resolution = resolution
        self.l          = length_scale
        self.sigma_f2   = signal_var
        self.sigma_n2   = noise_var
        
        # Grid dimensions
        self.n_cells = int(map_size / resolution)
        
        # Prior: mean = 0.5 (no information), σ² = 1.0 (maximum uncertainty)
        self.mu_grid    = np.full((self.n_cells, self.n_cells), 0.5)
        self.sigma_grid = np.ones((self.n_cells, self.n_cells))
        
        # Observation storage: (x_world, y_world, occupancy, edl_uncertainty)
        self.obs_X: List[np.ndarray] = []   # observation positions
        self.obs_y: List[float]      = []   # occupancy values
        self.obs_w: List[float]      = []   # weights (1 - EDL uncertainty)
        
        # Grid cell centers in world coordinates
        grid_1d = np.linspace(0, map_size, self.n_cells)
        xx, yy = np.meshgrid(grid_1d, grid_1d)
        self.grid_points = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (n²,2)
        
        print(f"GP Occupancy Map initialized: {self.n_cells}×{self.n_cells} cells, "
              f"resolution={resolution}m, l={length_scale}m")
    
    # ─── Coordinate conversion ───────────────────────────────────────────────
    
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """World coordinates (metres) → grid indices."""
        gx = int(np.clip(x / self.resolution, 0, self.n_cells - 1))
        gy = int(np.clip(y / self.resolution, 0, self.n_cells - 1))
        return gx, gy
    
    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Grid indices → world coordinates."""
        return gx * self.resolution, gy * self.resolution
    
    # ─── RBF Kernel ──────────────────────────────────────────────────────────
    
    def _rbf_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        Radial Basis Function (RBF) kernel matrix.
        
        k(x,x') = σ²_f · exp(-‖x-x'‖²/(2l²))
        
        High l → smooth map (distant observations influence each other)
        Low l  → spiky map (observations only affect nearby cells)
        """
        dists_sq = cdist(X1, X2, metric='sqeuclidean')
        return self.sigma_f2 * np.exp(-dists_sq / (2 * self.l ** 2))
    
    # ─── Add Observation ─────────────────────────────────────────────────────
    
    def add_observation(self, x: float, y: float, 
                        occupancy: float, edl_uncertainty: float = 0.0):
        """
        Record a new sensor observation.
        
        Args:
            x, y:            world position of the observed cell
            occupancy:       probability this cell is occupied (from EDL: prob_obstacle)
            edl_uncertainty: uncertainty from EDL module (0=confident, 1=no idea)
        
        EDL integration: weight = 1 - edl_uncertainty
          Confident detection (U=0.05) → weight=0.95 → trusted
          Uncertain detection  (U=0.80) → weight=0.20 → barely trusted
        """
        pos = np.array([x, y])
        weight = 1.0 - np.clip(edl_uncertainty, 0, 0.99)  # avoid zero weight
        
        self.obs_X.append(pos)
        self.obs_y.append(np.clip(occupancy, 0.01, 0.99))  # logit-safe
        self.obs_w.append(weight)
    
    def add_lidar_scan(self, robot_x: float, robot_y: float,
                       angles: np.ndarray, ranges: np.ndarray,
                       max_range: float = 5.0,
                       uncertainties: np.ndarray = None):
        """
        Process a full lidar scan using Bresenham ray casting.
        Free cells along the ray get low occupancy.
        Hit cell gets high occupancy.
        
        uncertainties: per-ray EDL uncertainty (optional)
        """
        if uncertainties is None:
            uncertainties = np.zeros(len(angles))
        
        for angle, dist, unc in zip(angles, ranges, uncertainties):
            # Hit position in world coordinates
            hit_x = robot_x + dist * np.cos(angle)
            hit_y = robot_y + dist * np.sin(angle)
            
            # Free cells along ray (sampled at resolution intervals)
            n_free = max(1, int(dist / self.resolution) - 1)
            for step in np.linspace(0, 0.9, n_free):
                fx = robot_x + step * dist * np.cos(angle)
                fy = robot_y + step * dist * np.sin(angle)
                self.add_observation(fx, fy, occupancy=0.05, edl_uncertainty=unc * 0.5)
            
            # Hit cell (if within range)
            if dist < max_range:
                self.add_observation(hit_x, hit_y, occupancy=0.90, edl_uncertainty=unc)
    
    # ─── GP Update (Sparse Approximation) ────────────────────────────────────
    
    def update_map(self, max_obs: int = 200):
        """
        Run GP inference to update the full map.
        
        For computational tractability, we use the most recent `max_obs` observations.
        Full GP is O(n³) — sparse approximation brings it to O(n²·m) where m << n.
        
        This is called after every N observations in a real system.
        """
        if len(self.obs_X) < 3:
            return
        
        # Use recent observations (sliding window for efficiency)
        n_use = min(len(self.obs_X), max_obs)
        X_obs = np.array(self.obs_X[-n_use:])         # (n, 2)
        y_obs = np.array(self.obs_y[-n_use:])         # (n,)
        w_obs = np.array(self.obs_w[-n_use:])         # (n,)
        
        # Center occupancy values for GP (work in [-0.5, 0.5] space)
        y_centered = y_obs - 0.5
        
        # Weighted observation noise: uncertain observations → higher noise
        noise_diag = self.sigma_n2 / (w_obs + 1e-6)  # (n,)
        
        # GP covariance matrices
        K_XX = self._rbf_kernel(X_obs, X_obs)         # (n,n) kernel matrix
        K_XX += np.diag(noise_diag)                   # add noise
        K_XX += np.eye(n_use) * 1e-6                  # numerical stability (jitter)
        
        # Solve linear system: alpha = K_XX⁻¹ y  (more stable than direct inverse)
        try:
            L = np.linalg.cholesky(K_XX)             # Cholesky: O(n³/3) but stable
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_centered))
        except np.linalg.LinAlgError:
            # Fallback if not positive definite
            alpha = np.linalg.lstsq(K_XX, y_centered, rcond=None)[0]
        
        # Batch prediction for all grid points (split into chunks for memory)
        chunk_size = 500
        mu_flat    = np.zeros(len(self.grid_points))
        sigma_flat = np.ones(len(self.grid_points))
        
        for start in range(0, len(self.grid_points), chunk_size):
            end = start + chunk_size
            X_pred = self.grid_points[start:end]
            
            K_Xp = self._rbf_kernel(X_obs, X_pred)    # (n, chunk)
            K_pp = self._rbf_kernel(X_pred, X_pred)   # (chunk, chunk)
            
            # Posterior mean: μ* = K_pX α
            mu_chunk = K_Xp.T @ alpha + 0.5           # re-add 0.5 offset
            
            # Posterior variance: σ²* = K_pp - K_pX K_XX⁻¹ K_Xp
            try:
                v = np.linalg.solve(L, K_Xp)
                sigma_chunk = np.diag(K_pp) - np.sum(v ** 2, axis=0)
            except Exception:
                sigma_chunk = np.diag(K_pp)
            
            mu_flat[start:end]    = np.clip(mu_chunk, 0, 1)
            sigma_flat[start:end] = np.clip(sigma_chunk, 0, 2)
        
        # Reshape to grid
        self.mu_grid    = mu_flat.reshape(self.n_cells, self.n_cells)
        self.sigma_grid = np.sqrt(np.abs(sigma_flat)).reshape(self.n_cells, self.n_cells)
    
    # ─── Query ───────────────────────────────────────────────────────────────
    
    def query(self, x: float, y: float) -> Tuple[float, float]:
        """
        Query the map at a world position.
        Returns (mean_occupancy, uncertainty).
        """
        gx, gy = self.world_to_grid(x, y)
        return float(self.mu_grid[gy, gx]), float(self.sigma_grid[gy, gx])
    
    def get_risk_map(self) -> np.ndarray:
        """
        Compute a risk map combining occupancy and uncertainty.
        
        Risk = μ + β·σ  (where β is risk aversion parameter)
        
        High μ, low σ  → Known obstacle      → high risk (avoid it)
        High μ, high σ → Possibly obstacle   → moderate risk
        Low μ, high σ  → Unknown free space  → moderate risk (worth exploring)
        Low μ, low σ   → Known free space    → low risk (safe to traverse)
        
        This is exactly what CVaR planning uses in Day 5-6.
        """
        beta = 1.5  # risk aversion (higher = more conservative)
        return np.clip(self.mu_grid + beta * self.sigma_grid, 0, 1)
    
    def get_entropy_map(self) -> np.ndarray:
        """
        Shannon entropy per cell: H = -μlog(μ) - (1-μ)log(1-μ)
        
        High entropy = cell is most uncertain (μ ≈ 0.5)
        This is the exploration signal for Active SLAM (Day 8-9):
        go to regions with highest entropy to reduce uncertainty fastest.
        """
        mu = np.clip(self.mu_grid, 1e-6, 1 - 1e-6)
        return -(mu * np.log(mu) + (1 - mu) * np.log(1 - mu))


# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION + VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def simulate_robot_mapping():
    """
    Simulate a robot exploring a room and building a GP map.
    Shows the uncertainty evolving as more observations come in.
    """
    np.random.seed(42)
    gp_map = GPOccupancyMap(map_size=10.0, resolution=0.25, length_scale=0.6)
    
    # ── Define environment (walls and obstacles) ──
    walls = []
    # Room boundary
    for x in np.arange(0.5, 9.5, 0.3):
        walls.extend([(x, 0.5), (x, 9.5)])
    for y in np.arange(0.5, 9.5, 0.3):
        walls.extend([(0.5, y), (9.5, y)])
    # Interior obstacles
    for x in np.arange(3.0, 6.0, 0.3):
        walls.append((x, 4.0))  # horizontal wall
    for y in np.arange(6.0, 9.0, 0.3):
        walls.append((7.0, y))  # vertical wall
    
    walls = np.array(walls)
    
    # ── Simulate robot path and lidar scans ──
    scan_angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)  # 72-beam lidar
    
    robot_path = [(2.0, 2.0), (4.0, 2.0), (6.0, 2.0),
                  (6.0, 4.0), (4.0, 4.0), (2.0, 4.0),
                  (2.0, 6.0), (4.0, 6.0), (5.0, 7.0),
                  (3.0, 7.5), (2.0, 8.0)]
    
    print("Simulating robot exploration...")
    snapshots = []
    
    for step, (rx, ry) in enumerate(robot_path):
        # Simulate lidar: find nearest wall per beam
        ranges, uncertainties = [], []
        for angle in scan_angles:
            min_dist = 5.0
            for wx, wy in walls:
                d = np.sqrt((wx - rx)**2 + (wy - ry)**2)
                bearing = np.arctan2(wy - ry, wx - rx)
                if d < min_dist and abs(bearing - angle) < 0.1:
                    min_dist = d
            # Add realistic noise (Gaussian sensor noise)
            noisy_dist = min_dist + np.random.randn() * 0.05
            ranges.append(max(0.1, noisy_dist))
            
            # Simulate EDL uncertainty: higher when range is max (no hit) or far
            unc = 0.05 + 0.2 * (noisy_dist / 5.0) + np.random.rand() * 0.05
            uncertainties.append(np.clip(unc, 0, 0.9))
        
        gp_map.add_lidar_scan(rx, ry, scan_angles, np.array(ranges),
                              uncertainties=np.array(uncertainties))
        
        # Update map every 3 steps (efficiency)
        if (step + 1) % 3 == 0:
            gp_map.update_map(max_obs=300)
            snapshots.append((step + 1, 
                              gp_map.mu_grid.copy(),
                              gp_map.sigma_grid.copy(),
                              (rx, ry)))
            print(f"  Step {step+1}/{len(robot_path)} — {len(gp_map.obs_X)} observations")
    
    # Final update
    gp_map.update_map(max_obs=500)
    
    # ── Visualization ──
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), facecolor='#0f172a')
    fig.suptitle('CogNav — Gaussian Process Occupancy Map\n'
                 'Uncertainty evolves as robot explores (σ² decreases with observations)',
                 color='white', fontsize=13, fontweight='bold')
    
    for i, (step, mu, sigma, pos) in enumerate(snapshots[:4]):
        ax = axes[0, i]
        ax.set_facecolor('#1e293b')
        im = ax.imshow(mu, cmap='RdYlGn_r', vmin=0, vmax=1, origin='lower')
        ax.set_title(f'Occupancy μ — Step {step}', color='white', fontsize=9)
        ax.scatter([pos[0]/0.25], [pos[1]/0.25], c='cyan', s=50, zorder=5)
        ax.tick_params(colors='#64748b')
        plt.colorbar(im, ax=ax, fraction=0.046)
        
        ax2 = axes[1, i]
        ax2.set_facecolor('#1e293b')
        im2 = ax2.imshow(sigma, cmap='plasma', vmin=0, vmax=1, origin='lower')
        ax2.set_title(f'Uncertainty σ — Step {step}\n(yellow=unknown, purple=known)',
                      color='white', fontsize=9)
        ax2.scatter([pos[0]/0.25], [pos[1]/0.25], c='cyan', s=50, zorder=5)
        ax2.tick_params(colors='#64748b')
        plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    plt.tight_layout()
    import os; os.makedirs('docs', exist_ok=True)
    plt.savefig('docs/gp_map_evolution.png', dpi=150, bbox_inches='tight',
                facecolor='#0f172a')
    plt.show()
    
    # ── Final 3-panel result figure ──
    fig2, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 6), facecolor='#0f172a')
    fig2.suptitle('CogNav — Final GP Map Results', color='white', fontsize=13)
    
    for ax, data, title, cmap, vmax in [
        (a1, gp_map.mu_grid, 'Occupancy Mean μ\n(red=obstacle, green=free)',
         'RdYlGn_r', 1.0),
        (a2, gp_map.sigma_grid, 'Uncertainty σ\n(yellow=unknown, dark=confident)',
         'plasma', 1.0),
        (a3, gp_map.get_risk_map(), 'Risk Map = μ + 1.5σ\n(input to CVaR planner Day 5)',
         'hot', 1.0)
    ]:
        ax.set_facecolor('#1e293b')
        im = ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, origin='lower')
        ax.set_title(title, color='white', fontsize=10)
        ax.tick_params(colors='#64748b')
        plt.colorbar(im, ax=ax, fraction=0.046)
        
        # Plot robot path
        for rx, ry in robot_path:
            ax.scatter([rx/0.25], [ry/0.25], c='cyan', s=15, alpha=0.7, zorder=5)
    
    plt.tight_layout()
    plt.savefig('docs/gp_map_final.png', dpi=150, bbox_inches='tight',
                facecolor='#0f172a')
    plt.show()
    print("✓ Saved: docs/gp_map_evolution.png, docs/gp_map_final.png")
    
    return gp_map


if __name__ == '__main__':
    gp_map = simulate_robot_mapping()
    
    # Quick stats
    print(f"\nFinal map statistics:")
    print(f"  Mean occupancy:   {gp_map.mu_grid.mean():.3f}")
    print(f"  Mean uncertainty: {gp_map.sigma_grid.mean():.3f}")
    print(f"  High-risk cells:  {(gp_map.get_risk_map() > 0.6).sum()} / {gp_map.n_cells**2}")
    print(f"  High-entropy cells: {(gp_map.get_entropy_map() > 0.5).sum()} "
          f"(targets for active exploration)")
    
    print("\n✓ GP Occupancy Map complete. Feed gp_map.get_risk_map() into CVaR planner (Day 5).")
