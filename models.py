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

# class RSSMState:
#     def __init__(self, h, s, mu, logvar):
#         """
#         Container for the state of the RSSM.
        
#         Args:
#             h: Deterministic state (GRU hidden state), shape (B, hidden_size)
#             s: Stochastic state (sampled latent), shape (B, latent_dim)
#             mu: Mean of the stochastic state distribution, shape (B, latent_dim)
#             logvar: Log variance of the stochastic state distribution, shape (B, latent_dim)
#         """
#         self.h = h      # Deterministic state h_t (GRU output)
#         self.s = s      # Stochastic state s_t (Sampled latent)
#         self.mu = mu    # Mean of the Gaussian distribution
#         self.logvar = logvar  # Log variance of the Gaussian distribution


class ConvEncoder(nn.Module):
    """
    Convolutional encoder for the world model.
    Details of layer sizes not provided in Dreamer or in Ha & Schmidhuber (2018)

    Instead, refer to:
    https://github.com/ctallec/world-models/blob/master/models/vae.py

    Encodes raw image observations o_t into an embedding vector.
    Architecture based on Ha & Schmidhuber (2018) as referenced in Dreamer/PlaNet.
    """
    def __init__(self):
        super().__init__()
        
        # input: (B, 3, 64, 64) assuming standard Dreamer preprocessing

        kernel_size = (4,4)

        self.act = nn.ReLU()

        # Encoder
        self.conv1 = nn.Conv2d(3, 32, kernel_size, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size, stride=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size, stride=2)
        self.conv4 = nn.Conv2d(128, 256, kernel_size, stride=2)
        self.flatten = nn.Flatten() # 2*2*256=1024
        self.encoder = nn.Sequential(
            self.conv1, self.act, 
            self.conv2, self.act, 
            self.conv3, self.act, 
            self.conv4, self.act, 
            self.flatten
        )

    def forward(self, x):
        """
        Args:
            x: Image observation o_t, shape (B, 3, 64, 64)
        Returns:
            embedding: Encoded observation, shape (B, 1024)
        """
        return self.encoder(x)


class ConvDecoder(nn.Module):
    """
    Convolutional decoder (observation model) for the world model.
    Details of layer sizes not provided in Dreamer or in Ha & Schmidhuber (2018)

    Instead, refer to:
    https://github.com/ctallec/world-models/blob/master/models/vae.py
    
    Reconstructs image o_t from the latent state (h_t, s_t).
    Architecture based on Ha & Schmidhuber (2018).
    """
    def __init__(self, latent_dim: int=30, hidden_size: int=200):
        super().__init__()
        
        # Input to decoder is usually h_t + s_t in Dreamer
        input_dim = hidden_size + latent_dim

        self.act = nn.ReLU()

        # Decoder
        self.fc_up = nn.Linear(input_dim, 1024)
        self.upconv1 = nn.ConvTranspose2d(1024, 128, 5, stride=2)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 5, stride=2)
        self.upconv3 = nn.ConvTranspose2d(64, 32, 6, stride=2)
        self.upconv4 = nn.ConvTranspose2d(32, 3, 6, stride=2)
        self.decoder = nn.Sequential(
            self.upconv1, self.act,
            self.upconv2, self.act, 
            self.upconv3, self.act, 
            self.upconv4
        )

    def forward(self, h, s):
        """
        Args:
            h: Deterministic state h_t
            s: Stochastic state s_t
        Returns:
            reconstruction: Predicted image distribution mean (B, 3, 64, 64)
        """
        # Concatenate h and s to form the input for the decoder
        # Dreamer V1 usually concatenates them.
        z = torch.cat([h, s], dim=1)
        
        # Reshape for deconvolution after the linear layer
        x = self.fc_up(z)
        x = x.view(-1, 1024, 1, 1) # Reshape to (B, C, H, W) for ConvTranspose2d
        x = self.act(x)
        # Rest of deconv layers
        x = self.decoder(x)

        return x


# class GRUCellSeq(nn.Module):
#     def __init__(self, input_size: int, hidden_size: int=200, batch_first=False):
#         super().__init__()
#         self.cell = nn.GRUCell(input_size, hidden_size)
#         self.hidden_size = hidden_size
#         self.batch_first = batch_first

#     def forward(self, x, h_prev=None):
#         # x: (seq_len, batch, input_size) or 
#         # (batch, seq_len, input_size) if batch_first=True
        
#         if self.batch_first:
#             x = x.transpose(0, 1)  # -> (seq_len, batch, input_size)
#         seq_len, batch, _ = x.shape
#         if h_prev is None:
#             h_t = x.new_zeros(batch, self.hidden_size)   # <- init hidden
#         else:
#             h_t = h_prev                                 # <- init from caller

#         outputs = []
#         for t in range(seq_len):
#             h_t = self.cell(x[t], h_t)                  # <- previous hidden used, new hidden produced
#             outputs.append(h_t.unsqueeze(0))
#         outputs = torch.cat(outputs, dim=0)  # (seq_len, batch, hidden)
#         if self.batch_first:
#             outputs = outputs.transpose(0, 1)  # (batch, seq_len, hidden)
#         return outputs, h_t                         # <- final hidden returned



class RSSM(nn.Module):
    """
    Recurrent State-Space Model (RSSM).
    
    Implements the latent dynamics model described in PlaNet and Dreamer.
    It combines a deterministic RNN with a stochastic state-space model.
    """
    def __init__(self, action_dim: int=3, latent_dim: int=30, hidden_size: int=200, encoder_dim: int=1024):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.encoder_dim = encoder_dim

        # Deterministic Path (RNN)
        # Corresponds to f(h_{t-1}, s_{t-1}, a_{t-1}) in PlaNet
        # Input: Concat(s_{t-1}, a_{t-1}) -> Output: h_t
        self.gru = nn.GRUCell(latent_dim + action_dim, hidden_size)

        # Transition Model (Prior) -  "Dreamer"
        # Corresponds to p(s_t | h_t) in PlaNet
        # Used for "Imagination" (predicting ahead without seeing images)
        # Input: h_t -> Output: mu, logvar of s_t
        self.fc_prior = nn.Linear(hidden_size, hidden_size)
        self.act = nn.ReLU()
        self.prior_mu = nn.Linear(hidden_size, latent_dim)
        self.prior_logvar = nn.Linear(hidden_size, latent_dim)

        # Representation Model (Posterior) - "Observer"
        # Corresponds to q(s_t | h_t, o_t) in PlaNet
        # Used during training to infer the state from the image
        # Input: Concat(h_t, embed_t) -> Output: mu, logvar of s_t
        self.fc_post = nn.Linear(hidden_size + encoder_dim, hidden_size)
        self.post_mu = nn.Linear(hidden_size, latent_dim)
        self.post_logvar = nn.Linear(hidden_size, latent_dim)

    def deterministic_step(self, s_prev, h_prev, a_prev):
        f"""
        Updates the deterministic state h_t given the previous state and action.

        h_t = f(h_{t-1}, s_{t-1}, a_{t-1})
        "...implemented as a recurrent neural network (RNN)."

        
        Args:
            s_prev: Previous stochastic state s_{t-1}, shape (B, latent_dim)
            h_prev: Previous deterministic state h_{t-1}, shape (B, hidden_size)
            a_prev: Previous action a_{t-1}, shape (B, action_dim)
            
        Returns:
            h_t: New deterministic state, shape (B, hidden_size)
        """
        x = torch.cat((s_prev, a_prev), dim=1)
        h_t = self.gru(x, h_prev)
        return h_t

    def prior_step(self, h_t):
        """
        TRANSITION MODEL
        Calculates the prior distribution p(s_t | h_t).
        s_t ~ p(s_t | h_t)
        "The transition model is Gaussian with mean and variance parametrized by a 
        feed-forward neural network"
        
        Args:
            h_t: Current deterministic state, shape (B, hidden_size)
            
        Returns:
            mu: Mean of the prior, shape (B, latent_dim)
            logvar: Log variance of the prior, shape (B, latent_dim)
        """
        x = self.fc_prior(h_t)
        x = self.act(x)
        mu = self.prior_mu(x)
        logvar = self.prior_logvar(x)
        return mu, logvar
    
    def posterior_step(self, h_t, embed_t):
        """
        REPRESENTATION MODEL
        Calculates the Posterior distribution q(s_t | h_t, o_t).
        "Since the model is non-linear, we cannot directly compute the state posteriors...
        Instead, we use an encoder q to infer approximate state posteriors from past
        observations and actions, where q is a diagonal Gaussian with mean and var
        parametrized by a CNN followed by a feed-forward neural network"
        
        Args:
            h_t: Current deterministic state, shape (B, hidden_size)
            embed_t: Embedding of current observation o_t, shape (B, encoder_dim)
            
        Returns:
            mu: Mean of the posterior, shape (B, latent_dim)
            logvar: Log variance of the posterior, shape (B, latent_dim)
        """
        x = torch.cat((h_t, embed_t), dim=1)
        x = self.fc_post(x)
        x = self.act(x)
        mu = self.post_mu(x)
        logvar = self.post_logvar(x)
        return mu, logvar

    def step(self, s_prev, h_prev, a_prev, embed=None):
        
        # deterministic state prediction (GRU)
        h_t = self.deterministic_step(s_prev, h_prev, a_prev)

        # prior step: predict state from history
        prior_mu, prior_logvar = self.prior_step(h_t)
        # use these during DREAMING
        mu, logvar = prior_mu, prior_logvar
        
        # posterior step
        post_mu, post_logvar = None, None
        if embed is not None:
            post_mu, post_logvar = self.posterior_step(h_t, embed)
            # use these during TRAINING
            mu, logvar = post_mu, post_logvar

        # compute std dev from log variance
        std = torch.exp(0.5 * logvar)
        
        # sample the new state
        # REPARAMETRIZAITON TRICK
        s_t = mu + (std * torch.randn_like(mu))

        return s_t, h_t, prior_mu, prior_logvar, post_mu, post_logvar

        

class WorldModel(nn.Module):
    def __init__(self):
        
        self.encoder = ConvEncoder()
        self.decoder = ConvDecoder()
        self.rssm = RSSM()

    def forward(self, observations, actions):
        # Observations: (B, T, H, W, C)
        # Actions: (B, T, ActionDim)

        B = actions.size(0)
        T = actions.size(1)
        ActDim = actions.size(2)

        # Switch input observation axes from (B, T, H, W, C) to (B, T, C, H, W)
        observations = observations.permute(0, 1, 4, 2, 3)

        # Move all images to first dim for efficient processing
        # (B, T, C, H, W) -> (B*T, C, H, W)
        observations = observations.reshape(-1, observations.size(2), observations.size(3), observations.size(4))

        embeds = self.encoder(observations)
        embeds = embeds.view(B, T, -1)

        h_prev = torch.zeros(B, self.rssm.hidden_size)
        s_prev = torch.zeros(B, self.rssm.latent_dim)
        a_prev = torch.zeros(B, ActDim)

        outputs = []

        for t in range(T):
            s_t, h_t, prior_mu, prior_logvar, post_mu, post_logvar = self.rssm.step(
                s_prev, h_prev, a_prev, embed=embeds[:, t])

            outputs.append({
                's': s_t,
                'prior_mu': prior_mu,
                'prior_logvar': prior_logvar,
                'post_mu': post_mu, 
                'pos_logvar': post_logvar
            })

            s_prev, h_prev, a_prev = s_t, h_t, actions[:, t]

        