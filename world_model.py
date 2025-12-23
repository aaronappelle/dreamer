import numpy as np
import torch
import torch.nn as nn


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

        kernel_size = (4, 4)

        self.act = nn.ReLU()  # nn.ELU() #

        # Encoder
        self.conv1 = nn.Conv2d(3, 32, kernel_size, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size, stride=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size, stride=2)
        self.conv4 = nn.Conv2d(128, 256, kernel_size, stride=2)
        self.flatten = nn.Flatten()  # 2*2*256=1024
        self.encoder = nn.Sequential(
            self.conv1,
            self.act,
            self.conv2,
            self.act,
            self.conv3,
            self.act,
            self.conv4,
            self.act,
            self.flatten,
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

    def __init__(self, latent_dim: int = 30, hidden_size: int = 200):
        super().__init__()

        # Input to decoder is usually h_t + s_t in Dreamer
        input_dim = hidden_size + latent_dim

        self.act = nn.ReLU()  # nn.ELU()

        # Decoder
        self.fc_up = nn.Linear(input_dim, 1024)
        self.upconv1 = nn.ConvTranspose2d(1024, 128, 5, stride=2)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 5, stride=2)
        self.upconv3 = nn.ConvTranspose2d(64, 32, 6, stride=2)
        self.upconv4 = nn.ConvTranspose2d(32, 3, 6, stride=2)
        self.decoder = nn.Sequential(
            self.upconv1,
            self.act,
            self.upconv2,
            self.act,
            self.upconv3,
            self.act,
            self.upconv4,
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
        x = x.view(-1, 1024, 1, 1)  # Reshape to (B, C, H, W) for ConvTranspose2d
        x = self.act(x)
        # Rest of deconv layers
        x = self.decoder(x)

        return x


class Reward(nn.Module):
    """
    PlaNet: "The reward model is a scalar Gaussian with mean parameterized by a feed-forward neural network and unit variance.
    Note that the log-likelihood under a Gaussian distribution with unit variance equals the mean squared error up to a constant.

    Here, we output a single scalar value, which is to be the "mean" of the reward
    """

    def __init__(
        self, latent_dim: int = 30, rssm_hidden: int = 200, hidden_dim: int = 300
    ):
        super().__init__()
        input_dim = latent_dim + rssm_hidden
        self.hidden_size = hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.act = nn.ELU()  # nn.ReLU() #

    def forward(self, h, s):
        x = torch.cat([h, s], dim=1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        x = self.out(x)
        return x


class Discount(nn.Module):
    """
    Model to predict the discount factor, p(continue)

    Dreamer, Section 3, "Learning Objective":
    In tasks with early termination, the world model also predicts the
    discount factor from each latent state to weigh the time steps in
    Equations 7 and 8 by the cumulative product of the predicted discount
    factors, so terms are weighted down based on how likely the imagined
    trajectory would have ended.

    Dreamer, Appendix A, "Discrete Control":
    We predict the discount factor from the latent state with a binary classifier that is trained
    towards the soft labels of 0 and gamma.
    """

    def __init__(
        self, latent_dim: int = 30, rssm_hidden: int = 200, hidden_dim: int = 300
    ):
        super().__init__()
        input_dim = latent_dim + rssm_hidden
        self.hidden_size = hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.act = nn.ELU()  # nn.ReLU() #

    def forward(self, h, s):
        x = torch.cat([h, s], dim=1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        x = self.out(x)
        return x


class RSSM(nn.Module):
    """
    Recurrent State-Space Model (RSSM).

    Implements the latent dynamics model described in PlaNet and Dreamer.
    It combines a deterministic RNN with a stochastic state-space model.

    Architecture (per Dreamer/PlaNet papers):
    - GRU state (h_t): 200 units (from PlaNet)
    - Dense MLP layers: 300 units (from Dreamer)
    - Stochastic state (s_t): 30 dimensions
    """

    def __init__(
        self,
        action_dim: int = 3,
        latent_dim: int = 30,
        hidden_size: int = 200,
        dense_hidden: int = 300,
        encoder_dim: int = 1024,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.hidden_size = hidden_size  # GRU state size (200)
        self.dense_hidden = dense_hidden  # MLP width (300)
        self.encoder_dim = encoder_dim

        # Deterministic Path (RNN)
        # Corresponds to f(h_{t-1}, s_{t-1}, a_{t-1}) in PlaNet
        # Input: Concat(s_{t-1}, a_{t-1}) -> Output: h_t
        # PlaNet: "a GRU with 200 units as deterministic path"
        self.gru = nn.GRUCell(latent_dim + action_dim, hidden_size)

        # Transition Model (Prior) -  "Dreamer"
        # Corresponds to p(s_t | h_t) in PlaNet
        # Used for "Imagination" (predicting ahead without seeing images)
        # Input: h_t (200) -> Output: mu, logvar of s_t (30)
        # Dreamer: "all other functions as three dense layers of size 300"
        self.fc_prior1 = nn.Linear(hidden_size, dense_hidden)
        self.fc_prior2 = nn.Linear(dense_hidden, dense_hidden)
        self.fc_prior3 = nn.Linear(dense_hidden, dense_hidden)
        self.act = nn.ELU()
        self.prior_mu = nn.Linear(dense_hidden, latent_dim)
        self.prior_logvar = nn.Linear(dense_hidden, latent_dim)

        # Representation Model (Posterior) - "Observer"
        # Corresponds to q(s_t | h_t, o_t) in PlaNet
        # Used during training to infer the state from the image
        # Input: Concat(h_t, embed_t) = (200 + 1024) -> Output: mu, logvar of s_t (30)
        self.fc_post1 = nn.Linear(hidden_size + encoder_dim, dense_hidden)
        self.fc_post2 = nn.Linear(dense_hidden, dense_hidden)
        self.fc_post3 = nn.Linear(dense_hidden, dense_hidden)
        self.post_mu = nn.Linear(dense_hidden, latent_dim)
        self.post_logvar = nn.Linear(dense_hidden, latent_dim)

    def deterministic_step(self, s_prev, h_prev, a_prev):
        """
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
        x = self.fc_prior1(h_t)
        x = self.act(x)
        x = self.fc_prior2(x)
        x = self.act(x)
        x = self.fc_prior3(x)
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
        x = self.fc_post1(x)
        x = self.act(x)
        x = self.fc_post2(x)
        x = self.act(x)
        x = self.fc_post3(x)
        x = self.act(x)
        mu = self.post_mu(x)
        logvar = self.post_logvar(x)
        return mu, logvar

    def step(self, s_prev, h_prev, a_prev, embed=None):
        """
        Executes one step of the RSSM latent dynamics.

        This method integrates the deterministic path (RNN) with the stochastic path
        (Prior and/or Posterior).

        Args:
            s_prev: Previous stochastic state s_{t-1}, shape (B, latent_dim)
            h_prev: Previous deterministic state h_{t-1}, shape (B, hidden_size)
            a_prev: Previous action a_{t-1}, shape (B, action_dim)
            embed: (Optional) Encoded observation o_t, shape (B, encoder_dim)
                   If provided, computes the posterior (for training).
                   If None, uses only the prior (for dreaming).

        Returns:
            s_t: Sampled stochastic state for step t, shape (B, latent_dim)
            h_t: Updated deterministic state for step t, shape (B, hidden_size)
            prior_mu: Mean of the prior distribution, shape (B, latent_dim)
            prior_logvar: Log variance of the prior distribution, shape (B, latent_dim)
            post_mu: Mean of the posterior distribution (None if embed is None), shape (B, latent_dim)
            post_logvar: Log variance of the posterior distribution (None if embed is None), shape (B, latent_dim)
        """

        # deterministic state prediction (GRU)
        h_t = self.deterministic_step(s_prev, h_prev, a_prev)

        # prior step: predict state from history
        prior_mu, prior_logvar = self.prior_step(h_t)
        # use these during DREAMING
        mu, logvar = prior_mu, prior_logvar

        # posterior step: IF WE PROVIDE the embedding of o_t,
        # this is the "training" phase: we're updating the state based on the
        # ACTUAL observation, instead of our
        post_mu, post_logvar = None, None
        if embed is not None:
            post_mu, post_logvar = self.posterior_step(h_t, embed)
            # use these during TRAINING
            mu, logvar = post_mu, post_logvar

        # compute std dev from log variance
        std = torch.exp(0.5 * logvar)

        # sample the new state
        # REPARAMETERIZATION TRICK
        s_t = mu + (std * torch.randn_like(mu))

        return s_t, h_t, prior_mu, prior_logvar, post_mu, post_logvar


class WorldModel(nn.Module):
    """
    The World Model container class.

    Combines the Encoder, Decoder, and RSSM to learn a latent dynamics model
    from visual observations and actions.

    Components:
        - Encoder: Compresses images into embeddings (o_t -> embed_t).
        - RSSM: Learns latent dynamics and transitions (embed_t, a_{t-1} -> s_t, h_t).
        - Decoder: Reconstructs images from latent states (s_t, h_t -> o_t_recon).
    """

    def __init__(self, action_dim: int):
        super().__init__()

        self.encoder = ConvEncoder()
        self.decoder = ConvDecoder()
        self.reward = Reward()
        self.discount = Discount()
        self.rssm = RSSM(action_dim)

    def forward(self, observations, actions):
        """
        Forward pass for training the world model.

        Takes a sequence of observations and actions, rolls out the RSSM to generate
        latent states, and reconstructs the observations.

        Args:
            observations: Batch of image sequences, shape (B, T, H, W, C)
                          Note: Buffer stores as (T, H, W, C), so batching adds B dim.
            actions: Batch of action sequences, shape (B, T, ActionDim)

        Returns:
            recon: Reconstructed image sequence, shape (B, T, C, H, W)
            res: Dictionary containing all intermediate states and distribution parameters:
                 - 's': Stochastic states (B, T, latent_dim)
                 - 'h': Deterministic states (B, T, hidden_size)
                 - 'prior_mu', 'prior_logvar': Prior distribution params
                 - 'post_mu', 'post_logvar': Posterior distribution params
        """
        # Observations: (B, T, H, W, C)
        # Actions: (B, T, ActionDim)

        B, T, H, W, C = observations.size()
        ActDim = actions.size(-1)
        assert actions.size(0) == B
        assert actions.size(1) == T

        # Switch input observation axes from (B, T, H, W, C) to (B, T, C, H, W)
        observations = observations.permute(0, 1, 4, 2, 3)
        # Move all images to first dim for efficient processing
        # (B, T, C, H, W) -> (B*T, C, H, W)
        observations = observations.reshape(-1, C, H, W)

        embeds = self.encoder(observations)
        embeds = embeds.view(B, T, -1)

        h_prev = torch.zeros(B, self.rssm.hidden_size).to(actions.device)
        s_prev = torch.zeros(B, self.rssm.latent_dim).to(actions.device)
        a_prev = torch.zeros(B, ActDim).to(actions.device)

        outputs = []

        for t in range(T):
            # NOTE: here we do provide the embeds so that we learn the WM with *access* to the
            # embedded frame observations
            # Later, when dreaming, we don't provide them, we use only the prior model to predict s_t
            s_t, h_t, prior_mu, prior_logvar, post_mu, post_logvar = self.rssm.step(
                s_prev, h_prev, actions[:, t], embed=embeds[:, t]
            )

            outputs.append(
                {
                    "s": s_t,
                    "h": h_t,
                    "prior_mu": prior_mu,
                    "prior_logvar": prior_logvar,
                    "post_mu": post_mu,
                    "post_logvar": post_logvar,
                }
            )

            s_prev, h_prev = s_t, h_t

        res = {}

        for key in outputs[0].keys():
            res[key] = torch.stack([x[key] for x in outputs], dim=1)

        # Reconstruct images
        s = res["s"].view(B * T, -1)
        h = res["h"].view(B * T, -1)
        recon = self.decoder(h, s)
        # reshape to (B, T, C, H, W)
        recon = recon.reshape(B, T, 3, 64, 64)

        # Compute predicted rewards
        r_pred = self.reward(h, s).reshape(B, T)  # reward is scalar

        # Compute predicted discounts
        d_pred = self.discount(h, s).reshape(B, T)  # discount is a scalar

        res["r"] = r_pred
        res["d"] = d_pred

        return recon, res
