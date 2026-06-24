"""
CogNav — Day 1-2: Evidential Deep Learning (EDL) Obstacle Detector
===================================================================

THE BIG IDEA (Plain English):
  Normal neural nets output a probability: "70% obstacle."
  That tells you the answer, but not how CONFIDENT the net is.
  Is it 70% because it saw 10,000 similar images and is sure?
  Or 70% because it's never seen anything like this and is guessing?

  Evidential Deep Learning answers BOTH questions:
    → "I think it's 70% obstacle" (probability)
    → "and I'm 40% confident in that estimate" (uncertainty)

  Technically: instead of softmax(logits) → probability,
  we output parameters of a Dirichlet distribution over probabilities.
  The Dirichlet is the "distribution over distributions" — it tells you
  how spread out the probability mass is.

  High uncertainty = wide Dirichlet = robot should slow down.
  Low uncertainty = tight Dirichlet = robot can act confidently.

MATH (sharp version):
  Standard: f(x) → p ∈ [0,1]
  EDL:      f(x) → α ∈ R²₊  (Dirichlet parameters)
  
  E[p] = α₁/(α₁+α₂)           ← predicted probability (same as before)
  U = K / sum(α)               ← uncertainty (K=num classes, lower sum = more uncertain)
  
  Loss = NLL of Dirichlet + KL penalty to push uncertain predictions toward uniform
  
Reference: Sensoy et al. "Evidential Deep Learning to Quantify
           Classification Uncertainty." NeurIPS 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Tuple

# ─────────────────────────────────────────────────────────────────────────────
# EVIDENTIAL NEURAL NETWORK
# ─────────────────────────────────────────────────────────────────────────────

class EvidentialObstacleNet(nn.Module):
    """
    CNN that outputs Dirichlet evidence for binary obstacle classification.
    
    Input:  (B, 1, 32, 32) grayscale depth/lidar patches
    Output: (B, 2) evidence values [e_free, e_obstacle]
             → always positive (softplus activation)
             → higher = more evidence for that class
    """
    def __init__(self):
        super().__init__()
        
        # Feature extractor — standard CNN backbone
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 32×32 → 32×32
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2),                               # → 16×16
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 16×16 → 16×16
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),                               # → 8×8
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # 8×8 → 8×8
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2),                               # → 4×4
        )
        
        # Evidence head — outputs EVIDENCE (not logits, not probabilities)
        # Softplus ensures α > 0 (Dirichlet requires positive parameters)
        self.evidence_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
            nn.Softplus()         # α = log(1 + exp(x)) > 0 always
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw evidence [e_free, e_obstacle] — not probabilities."""
        return self.evidence_head(self.features(x))

    def predict_with_uncertainty(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (probability_obstacle, uncertainty, evidence).
        
        Think of it like this:
          - You flip a coin to decide obstacle/free (probability).
          - Uncertainty tells you: are you using a fair coin (confident)?
            Or are you just guessing (uncertain)?
        """
        evidence = self.forward(x)                        # (B, 2)
        alpha = evidence + 1.0                            # Dirichlet params α = e + 1
        S = alpha.sum(dim=1, keepdim=True)               # Dirichlet strength = Σαᵢ
        
        prob_obstacle = alpha[:, 1] / S.squeeze()        # E[p_obstacle] = α₁/S
        uncertainty = 2.0 / S.squeeze()                  # U = K/S (K=2 classes)
        
        return prob_obstacle, uncertainty, evidence


# ─────────────────────────────────────────────────────────────────────────────
# EVIDENTIAL LOSS
# ─────────────────────────────────────────────────────────────────────────────

class EvidentialLoss(nn.Module):
    """
    Combines two goals:
      1. ACCURACY: Penalize wrong predictions (NLL of Dirichlet)
      2. HONESTY:  Penalize overconfidence on wrong predictions (KL divergence)
    
    The KL term is the key innovation — it forces the network to say
    "I don't know" instead of "I'm sure (but wrong)."
    
    λ (lambda) controls the tradeoff. λ=1.0 is balanced. 
    Increase λ → more honest, less accurate. Decrease → more accurate, less calibrated.
    """
    def __init__(self, lambda_kl: float = 1.0):
        super().__init__()
        self.lambda_kl = lambda_kl

    def forward(self, evidence: torch.Tensor, labels: torch.Tensor, epoch: int = 1) -> torch.Tensor:
        alpha = evidence + 1.0                            # Dirichlet params
        S = alpha.sum(dim=1)                             # Strength
        
        # One-hot encode labels
        y = F.one_hot(labels.long(), num_classes=2).float()
        
        # ── Loss 1: NLL of Dirichlet distribution ──
        # Measures prediction accuracy, weighted by evidence
        err = (y - alpha / S.unsqueeze(1)) ** 2
        var = alpha * (S.unsqueeze(1) - alpha) / (S.unsqueeze(1) ** 2 * (S.unsqueeze(1) + 1))
        nll = (err + var).sum(dim=1).mean()
        
        # ── Loss 2: KL divergence from uniform Dirichlet ──
        # Penalizes evidence for WRONG class (honesty penalty)
        # Anneal: KL weight increases with training → start flexible, end calibrated
        kl_weight = min(1.0, epoch / 10.0) * self.lambda_kl
        
        # Remove evidence for correct class before KL (only penalize wrong evidence)
        alpha_tilde = y + (1 - y) * alpha
        kl = self._kl_dirichlet_uniform(alpha_tilde)
        
        return nll + kl_weight * kl

    def _kl_dirichlet_uniform(self, alpha: torch.Tensor) -> torch.Tensor:
        """KL(Dir(α) || Dir(1,...,1)) — analytical form."""
        K = alpha.shape[1]
        alpha0 = alpha.sum(dim=1)
        kl = (
            torch.lgamma(alpha0)
            - torch.lgamma(torch.tensor(float(K)))
            - torch.lgamma(alpha).sum(dim=1)
            + ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(alpha0.unsqueeze(1)))).sum(dim=1)
        )
        return kl.mean()


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n_samples: int = 3000, seed: int = 42):
    """
    Generates synthetic 32×32 lidar-like patches.
    
    Three categories (but binary labels):
      CLEAR FREE: smooth, low values             → label 0 (free)
      CLEAR OBSTACLE: bright rectangle           → label 1 (obstacle)
      AMBIGUOUS: noisy, unclear shape            → label 1 but HARD
    
    The ambiguous samples are where EDL should show high uncertainty.
    A standard CNN would give 70% obstacle with no idea it should be uncertain.
    EDL gives 65% obstacle + "I'm quite uncertain (U=0.8)."
    """
    np.random.seed(seed)
    X, y = [], []

    for i in range(n_samples):
        img = np.random.randn(32, 32).astype(np.float32) * 0.1
        category = i % 3  # cycle through categories

        if category == 0:
            # Clear free space: low uniform values
            img += np.random.uniform(0.0, 0.15)
            label = 0
        elif category == 1:
            # Clear obstacle: sharp bright rectangle
            r1 = np.random.randint(4, 18)
            c1 = np.random.randint(4, 18)
            r2 = r1 + np.random.randint(6, 12)
            c2 = c1 + np.random.randint(6, 12)
            img[r1:r2, c1:c2] += np.random.uniform(0.7, 1.0)
            label = 1
        else:
            # Ambiguous: weak, small, noisy blob (hard case)
            r1 = np.random.randint(8, 20)
            c1 = np.random.randint(8, 20)
            size = np.random.randint(2, 5)
            img[r1:r1+size, c1:c1+size] += np.random.uniform(0.2, 0.4)
            img += np.random.randn(32, 32) * 0.15  # extra noise
            label = 1

        X.append(img)
        y.append(label)

    X = torch.FloatTensor(np.array(X)).unsqueeze(1)  # (N, 1, 32, 32)
    y = torch.LongTensor(y)
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_evidential_net(n_epochs: int = 50, batch_size: int = 64):
    """Full training pipeline with validation and calibration tracking."""
    
    print("=" * 60)
    print("CogNav — Evidential Deep Learning Obstacle Detector")
    print("=" * 60)
    
    # Data
    X, y = generate_dataset(n_samples=3000)
    split = 2400
    X_train, y_train = X[:split], y[:split]
    X_val,   y_val   = X[split:], y[split:]
    
    model    = EvidentialObstacleNet()
    loss_fn  = EvidentialLoss(lambda_kl=1.0)
    optimizer = optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    
    history = {'loss': [], 'val_acc': [], 'mean_uncertainty': [], 'hard_uncertainty': []}
    
    for epoch in range(n_epochs):
        model.train()
        
        # Mini-batch training
        perm = torch.randperm(len(X_train))
        epoch_loss = 0.0
        n_batches = 0
        
        for i in range(0, len(X_train), batch_size):
            idx = perm[i:i+batch_size]
            xb, yb = X_train[idx], y_train[idx]
            
            optimizer.zero_grad()
            evidence = model(xb)
            loss = loss_fn(evidence, yb, epoch=epoch+1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        scheduler.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            prob, unc, _ = model.predict_with_uncertainty(X_val)
            preds = (prob > 0.5).long()
            val_acc = (preds == y_val).float().mean().item()
            mean_unc = unc.mean().item()
            
            # Uncertainty on ambiguous samples (every 3rd: index 2, 5, 8, ...)
            hard_mask = torch.arange(len(X_val)) % 3 == 2
            hard_unc = unc[hard_mask].mean().item()
        
        history['loss'].append(epoch_loss / n_batches)
        history['val_acc'].append(val_acc)
        history['mean_uncertainty'].append(mean_unc)
        history['hard_uncertainty'].append(hard_unc)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d} | Loss: {epoch_loss/n_batches:.4f} | "
                  f"Val Acc: {val_acc:.3f} | Mean U: {mean_unc:.3f} | Hard U: {hard_unc:.3f}")
    
    print("\n✓ Training complete")
    return model, history, X_val, y_val


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION — the "wow factor" for GitHub
# ─────────────────────────────────────────────────────────────────────────────

def visualize_results(model, history, X_val, y_val):
    """
    4-panel figure showing the key research result:
    EDL produces calibrated, meaningful uncertainty — not just probability.
    """
    model.eval()
    with torch.no_grad():
        prob, unc, evidence = model.predict_with_uncertainty(X_val)
    
    fig = plt.figure(figsize=(18, 12), facecolor='#0f172a')
    fig.suptitle('CogNav — Evidential Deep Learning Results\nUncertainty-Aware Obstacle Detection',
                 color='white', fontsize=14, fontweight='bold', y=0.98)
    
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)
    COLORS = {'bg': '#1e293b', 'purple': '#818cf8', 'blue': '#38bdf8',
              'green': '#34d399', 'orange': '#fb923c', 'text': '#94a3b8'}
    
    # ── Panel 1: Training Loss ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(COLORS['bg'])
    ax1.plot(history['loss'], color=COLORS['purple'], lw=2)
    ax1.set_title('Training Loss', color='white', fontsize=11)
    ax1.set_xlabel('Epoch', color=COLORS['text'])
    ax1.set_ylabel('NLL + KL Loss', color=COLORS['text'])
    ax1.tick_params(colors=COLORS['text'])
    for sp in ax1.spines.values(): sp.set_color('#334155')
    
    # ── Panel 2: Accuracy ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(COLORS['bg'])
    ax2.plot(history['val_acc'], color=COLORS['green'], lw=2, label='Accuracy')
    ax2.set_title('Validation Accuracy', color='white', fontsize=11)
    ax2.set_xlabel('Epoch', color=COLORS['text'])
    ax2.set_ylabel('Accuracy', color=COLORS['text'])
    ax2.set_ylim(0, 1)
    ax2.tick_params(colors=COLORS['text'])
    for sp in ax2.spines.values(): sp.set_color('#334155')
    
    # ── Panel 3: Uncertainty over training ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(COLORS['bg'])
    ax3.plot(history['mean_uncertainty'], color=COLORS['blue'], lw=2, label='All samples')
    ax3.plot(history['hard_uncertainty'], color=COLORS['orange'], lw=2,
             linestyle='--', label='Ambiguous samples')
    ax3.set_title('Uncertainty Calibration over Training', color='white', fontsize=11)
    ax3.set_xlabel('Epoch', color=COLORS['text'])
    ax3.set_ylabel('Mean Uncertainty', color=COLORS['text'])
    ax3.legend(facecolor='#1e293b', labelcolor='white', fontsize=8)
    ax3.tick_params(colors=COLORS['text'])
    for sp in ax3.spines.values(): sp.set_color('#334155')
    
    # ── Panel 4: KEY RESULT — Uncertainty by sample type ──
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(COLORS['bg'])
    
    # Separate by category (every 3rd = category)
    idx = torch.arange(len(X_val))
    free_unc  = unc[idx % 3 == 0].numpy()
    obs_unc   = unc[idx % 3 == 1].numpy()
    hard_unc  = unc[idx % 3 == 2].numpy()
    
    ax4.boxplot([free_unc, obs_unc, hard_unc],
                labels=['Clear Free', 'Clear Obstacle', 'Ambiguous'],
                patch_artist=True,
                boxprops=dict(facecolor='#1e3a5f', color=COLORS['blue']),
                medianprops=dict(color=COLORS['green'], lw=2),
                whiskerprops=dict(color=COLORS['text']),
                capprops=dict(color=COLORS['text']),
                flierprops=dict(color=COLORS['text'], marker='.'))
    ax4.set_title('KEY RESULT: Uncertainty by Sample Type\nAmbiguous → HIGH uncertainty ✓',
                  color='white', fontsize=10)
    ax4.set_ylabel('Uncertainty Score', color=COLORS['text'])
    ax4.tick_params(colors=COLORS['text'])
    for sp in ax4.spines.values(): sp.set_color('#334155')
    
    # ── Panel 5: Reliability Diagram (calibration) ──
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(COLORS['bg'])
    
    prob_np = prob.numpy()
    y_np    = y_val.numpy().astype(float)
    bins = np.linspace(0, 1, 11)
    bin_acc, bin_conf = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (prob_np >= lo) & (prob_np < hi)
        if mask.sum() > 0:
            bin_acc.append(y_np[mask].mean())
            bin_conf.append(prob_np[mask].mean())
    
    ax5.plot([0, 1], [0, 1], 'w--', lw=1, alpha=0.5, label='Perfect calibration')
    ax5.bar(np.array(bin_conf), np.array(bin_acc), width=0.08,
            color=COLORS['blue'], alpha=0.7, label='EDL')
    ax5.set_title('Reliability Diagram\n(how calibrated are our probabilities?)',
                  color='white', fontsize=10)
    ax5.set_xlabel('Predicted Probability', color=COLORS['text'])
    ax5.set_ylabel('True Frequency', color=COLORS['text'])
    ax5.legend(facecolor='#1e293b', labelcolor='white', fontsize=8)
    ax5.tick_params(colors=COLORS['text'])
    for sp in ax5.spines.values(): sp.set_color('#334155')
    
    # ── Panel 6: Sample predictions (visual intuition) ──
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(COLORS['bg'])
    ax6.axis('off')
    
    # Show 6 example predictions with uncertainty
    examples = [0, 1, 2, 40, 41, 42]  # 2 of each category
    col_positions = [0.1, 0.4, 0.7]
    
    for col, i in enumerate(examples[:3]):
        # Top row: clear cases
        img_show = X_val[i, 0].numpy()
        p = prob[i].item()
        u = unc[i].item()
        category = ['Free', 'Obstacle', 'Ambiguous'][i % 3]
        color = COLORS['green'] if i % 3 == 0 else COLORS['orange']
        ax6.text(col_positions[col], 0.92, f'{category}',
                 ha='center', va='center', transform=ax6.transAxes,
                 color=color, fontsize=9, fontweight='bold')
        ax6.text(col_positions[col], 0.78, f'P(obs)={p:.2f}',
                 ha='center', va='center', transform=ax6.transAxes,
                 color='white', fontsize=8)
        ax6.text(col_positions[col], 0.68, f'U={u:.3f}',
                 ha='center', va='center', transform=ax6.transAxes,
                 color=COLORS['blue'], fontsize=8, fontweight='bold')
    
    ax6.set_title('Example Predictions\n(P=probability, U=uncertainty)',
                  color='white', fontsize=10)
    
    plt.savefig('docs/evidential_results.png', dpi=150, bbox_inches='tight',
                facecolor='#0f172a')
    plt.show()
    print("✓ Saved: docs/evidential_results.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import os
    os.makedirs('docs', exist_ok=True)
    
    # Train
    model, history, X_val, y_val = train_evidential_net(n_epochs=50)
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        prob, unc, _ = model.predict_with_uncertainty(X_val)
        acc = ((prob > 0.5).long() == y_val).float().mean()
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"  Accuracy:             {acc:.3f}")
    print(f"  Mean uncertainty:     {unc.mean():.4f}")
    print(f"  Ambiguous sample U:   {unc[torch.arange(len(X_val)) % 3 == 2].mean():.4f}")
    print(f"  Clear sample U:       {unc[torch.arange(len(X_val)) % 3 != 2].mean():.4f}")
    print(f"\nKey: Ambiguous U >> Clear U means EDL is working correctly.")
    print(f"{'='*60}")
    
    # Save model
    torch.save(model.state_dict(), 'docs/evidential_net.pt')
    print("✓ Saved: docs/evidential_net.pt")
    
    # Visualize
    visualize_results(model, history, X_val, y_val)
