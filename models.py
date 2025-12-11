import torch
import torch.nn as nn
import numpy as np

# class ConvVAE(nn.Module):
#     """
#     Details of layer sizes not provided in Dreamer or in Ha & Schmidhuber (2018)

#     Instead, refer to:
#     https://github.com/ctallec/world-models/blob/master/models/vae.py

#     """
#     def __init__(self, latent_dim: int=30):
#         super().__init__()
        
#         # input: (B,H,W,3)

#         kernel_size = (4,4)

#         self.act = nn.ReLU()

#         # Encoder
#         self.conv1 = self.Conv2d(3,32,kernel_size,stride=2)
#         self.conv2 = self.Conv2d(32,64,kernel_size,stride=2)
#         self.conv3 = self.Conv2d(64,128,kernel_size,stride=2)
#         self.conv4 = self.Conv2d(128,256,kernel_size,stride=2)
#         self.flatten = nn.Flatten() # 2*2*256=1024
#         self.encoder = nn.Sequential(
#             self.conv1, self.act, 
#             self.conv2, self.act, 
#             self.conv3, self.act, 
#             self.conv4, self.act, 
#             self.flatten
#         )
        
#         # Latent
#         self.fc_mu = nn.Linear(1024, latent_dim)
#         self.fc_logvar = nn.Linear(1024, latent_dim)

#         # Decoder
#         self.fc_up = nn.Linear(latent_dim, 1024)
#         self.upconv1 = nn.ConvTranspose2d(1024, 128, 5, stride=2)
#         self.upconv2 = nn.ConvTranspose2d(128, 64, 5, stride=2)
#         self.upconv3 = nn.ConvTranspose2d(64, 32, 6, stride=2)
#         self.upconv4 = nn.ConvTranspose2d(32, 3, 6, stride=2)
#         self.decoder = nn.Sequential(
#             self.fc_up, self.act, 
#             self.upconv1, self.act,
#             self.upconv2, self.act, 
#             self.upconv3, self.act, 
#             self.upconv4
#         )

#     def encode(self, x):
#         x = self.encoder(x)
#         mu = self.fc_mu(x)
#         logvar = self.fc_logvar(x)
#         return mu, logvar

#     def reparam(self, mu, logvar):
#         # mu: (B, latent_dim)
#         # logvar: (B, latent_dim)
#         std = np.exp(0.5 * logvar)
#         eps = torch.randn_like(mu)
#         z = mu + std * eps
#         return z

#     def decode(self, z):
#         return self.decoder(z)

#     def forward(self, x):
#         mu, logvar = self.encode(x)
#         z = self.reparam(mu, logvar)
#         x_recon = self.decode(z)
#         return x_recon




class Encoder(nn.Module):
    """
    Details of layer sizes not provided in Dreamer or in Ha & Schmidhuber (2018)

    Instead, refer to:
    https://github.com/ctallec/world-models/blob/master/models/vae.py

    """
    def __init__(self, latent_dim: int=30):
        super().__init__()
        
        # input: (B,H,W,3)

        kernel_size = (4,4)

        self.act = nn.ReLU()

        # Encoder
        self.conv1 = self.Conv2d(3,32,kernel_size,stride=2)
        self.conv2 = self.Conv2d(32,64,kernel_size,stride=2)
        self.conv3 = self.Conv2d(64,128,kernel_size,stride=2)
        self.conv4 = self.Conv2d(128,256,kernel_size,stride=2)
        self.flatten = nn.Flatten() # 2*2*256=1024
        self.encoder = nn.Sequential(
            self.conv1, self.act, 
            self.conv2, self.act, 
            self.conv3, self.act, 
            self.conv4, self.act, 
            self.flatten
        )

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    """
    Details of layer sizes not provided in Dreamer or in Ha & Schmidhuber (2018)

    Instead, refer to:
    https://github.com/ctallec/world-models/blob/master/models/vae.py

    """
    def __init__(self, latent_dim: int=30):
        super().__init__()
        
        # input: (B,H,W,3)

        self.act = nn.ReLU()


        # Decoder
        self.fc_up = nn.Linear(latent_dim, 1024)
        self.upconv1 = nn.ConvTranspose2d(1024, 128, 5, stride=2)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 5, stride=2)
        self.upconv3 = nn.ConvTranspose2d(64, 32, 6, stride=2)
        self.upconv4 = nn.ConvTranspose2d(32, 3, 6, stride=2)
        self.decoder = nn.Sequential(
            self.fc_up, self.act, 
            self.upconv1, self.act,
            self.upconv2, self.act, 
            self.upconv3, self.act, 
            self.upconv4
        )

    def forward(self, z):
        return self.decode(z)