import torch
import torch.nn as nn
import torch.optim as optim
from utils import DEVICE, GAN_LEARNING_RATE, INPUT_DIM, FEATURE_DIM

# Generator Network
class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, output_dim),
            nn.Tanh() # Output normalized between -1 and 1
        )

    def forward(self, z):
        return self.model(z)

# Discriminator Network
class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid() # Probability of being real
        )

    def forward(self, x):
        return self.model(x)

class GAN:
    def __init__(self, feature_dim=FEATURE_DIM):
        self.feature_dim = feature_dim
        self.generator = Generator(INPUT_DIM, self.feature_dim).to(DEVICE)
        self.discriminator = Discriminator(self.feature_dim).to(DEVICE)
        
        self.optimizer_G = optim.Adam(self.generator.parameters(), lr=GAN_LEARNING_RATE)
        self.optimizer_D = optim.Adam(self.discriminator.parameters(), lr=GAN_LEARNING_RATE)
        
        self.criterion = nn.BCELoss()

    def train_step(self, real_data):
        batch_size = real_data.size(0)
        
        # Labels
        real_labels = torch.ones(batch_size, 1).to(DEVICE)
        fake_labels = torch.zeros(batch_size, 1).to(DEVICE)

        # ---------------------
        #  Train Discriminator
        # ---------------------
        self.optimizer_D.zero_grad()

        # Real loss: max log(D(x)) -> min -log(D(x))
        outputs_real = self.discriminator(real_data)
        d_loss_real = self.criterion(outputs_real, real_labels)

        # Fake loss: max log(1 - D(G(z))) -> min -log(1 - D(G(z)))
        z = torch.randn(batch_size, INPUT_DIM).to(DEVICE)
        fake_data = self.generator(z)
        outputs_fake = self.discriminator(fake_data.detach()) # Detach to avoid G gradients
        d_loss_fake = self.criterion(outputs_fake, fake_labels)

        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        self.optimizer_D.step()

        # -----------------
        #  Train Generator
        # -----------------
        self.optimizer_G.zero_grad()

        # Generator loss: min log(1 - D(G(z))) <-> max log(D(G(z))) -> min -log(D(G(z)))
        # We use the heuristic non-saturating loss: min -log(D(G(z)))
        outputs_fake_for_g = self.discriminator(fake_data)
        g_loss = self.criterion(outputs_fake_for_g, real_labels) # Trick: treat fake as real

        g_loss.backward()
        self.optimizer_G.step()
        
        # Eq (1): min_G max_D V(D, G) = E[log D(x)] + E[log(1 - D(G(z)))]
        # This matches the standard GAN loss implementation.
        
        return d_loss.item(), g_loss.item()

    def generate_attack_samples(self, n_samples):
        with torch.no_grad():
            z = torch.randn(n_samples, INPUT_DIM).to(DEVICE)
            return self.generator(z)
