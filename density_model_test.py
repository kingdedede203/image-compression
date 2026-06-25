import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from scipy.stats import skewnorm

from train import NonParametricDensity


def test_density_convergence_with_plot():
    B, C, H, W = 16, 1, 8, 8
    epochs = 5000
    expand_epoch = 50

    skewness = 5.0
    loc = 2.0
    scale = 1.0

    model = NonParametricDensity(grid_size=1.0, sampling_points=10, in_channels=C)

    optimizer = optim.SGD([model.heights], lr=0.2)

    for epoch in range(epochs):
        y_np = skewnorm.rvs(skewness, loc=loc, scale=scale, size=(B, C, H, W))
        y = torch.tensor(y_np, dtype=torch.float32)

        if epoch == expand_epoch:
            model.expand(y)
            optimizer = optim.SGD([model.heights], lr=0.2, momentum=0)

        optimizer.zero_grad()
        loss = model.loss(y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        model.normalize()

    with torch.no_grad():
        grid_points = model.grid_points
        x_grid = torch.linspace(model.grid_start, model.grid_end, grid_points).numpy()

        learned_density = model.heights[0].numpy()
        true_density = skewnorm.pdf(x_grid, skewness, loc=loc, scale=scale)

        mse = np.mean((learned_density - true_density) ** 2)

        print(f"Grid Range: [{model.grid_start:.2f}, {model.grid_end:.2f}]")
        print(f"MSE: {mse:.6f}")

        plt.figure(figsize=(10, 6))
        plt.plot(
            x_grid,
            true_density,
            label="True Skewed Normal PDF",
            color="blue",
            linewidth=2,
        )

        plt.plot(
            x_grid,
            learned_density,
            label="Learned Density",
            color="orange",
            linestyle="--",
            linewidth=2,
        )

        plt.ylabel("Density")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        assert mse < 0.01, f"MSE too high: {mse}"


if __name__ == "__main__":
    test_density_convergence_with_plot()
