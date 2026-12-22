
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MazeCNN(BaseFeaturesExtractor):
    """CNN that preserves spatial information in the maze."""

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)

        channels, height, width = observation_space.shape

        self.cnn = nn.Sequential(
            nn.Conv2d(
                channels,
                32,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),

            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.as_tensor(
                observation_space.sample()[None]
            ).float()

            flattened_size = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(flattened_size, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.linear(self.cnn(observations))
