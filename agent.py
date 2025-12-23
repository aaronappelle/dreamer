import torch
import torch.nn as nn

from world_model import WorldModel


class Actor(nn.Module):
    """

    Implements the Actor part of the Dreamer agent as an MLP that
    takes in the state and outputs a vector of continuous actions of
    shape ActionDim (3 for Hopper)

    Policy network: q_phi(a_t | s_t)

    """

    def __init__(
        self,
        action_dim: int = 3,
        latent_dim: int = 30,
        rssm_hidden: int = 200,
        hidden_dim: int = 300,
    ):
        super().__init__()

        input_dim = latent_dim + rssm_hidden
        self.action_dim = action_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ELU()  # nn.ReLU()  #
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_std = nn.Linear(hidden_dim, action_dim)
        self.tanh = nn.Tanh()
        self.softp = nn.Softplus()
        # init the std deviation with high bias to encourage exploration at the start
        # otherwise, std initialized very small which results in actions clustered
        # near the mean of 0, only small joint movements
        nn.init.constant_(self.actor_std.bias, 5.0)

    def reparam(self, mu, sigma):
        """
        **Notes:**
        Dreamer, Appendix A, Model components
        "The action model outputs a tanh mean scaled by a factor of 5 and a softplus
        standard deviation for the Normal distribution that is then transformed
        using tanh"
        """

        z = mu + sigma * torch.randn_like(mu)  # randn_like uses same device as mu
        z = self.tanh(z)
        return z

    def forward(self, h, s):
        """
        **Notes:**
        See Dreamer eq. 3
        a_tau = tanh(mu_phi(s_tau) + sigma_phi(s_tau) epsilon), epsilon ~ Normal(0, I)

        Args:
            h: Deterministic state h_t
            s: Stochastic state s_t
        Returns:
            z: Action sampled from the action distribution, shape (batch_size, action_dim)
        """

        x = torch.cat([h, s], dim=1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))

        # "The action model outputs a tanh mean scaled by a factor of 5..."
        mu = self.actor_mean(x)
        mu = 5 * self.tanh(mu)
        # "...and a softplus standard deviation for the Normal distribution that
        # is then transformed using tanh"
        sigma = self.actor_std(x)
        sigma = self.softp(sigma)

        z = self.reparam(mu, sigma)

        return z


class Critic(nn.Module):
    """
    Value network: v_psi(s_t)

    Estimates the expected return from a given latent state.
    """

    def __init__(
        self, latent_dim: int = 30, rssm_hidden: int = 200, hidden_dim: int = 300
    ):
        super().__init__()

        input_dim = latent_dim + rssm_hidden
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.act = nn.ELU()

    def forward(self, h, s):
        x = torch.cat([h, s], dim=1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        x = self.out(x)
        return x


class DreamerAgent(nn.Module):
    def __init__(self, action_dim: int):
        super().__init__()

        self.actor = Actor(action_dim=action_dim)
        self.critic = Critic()

    def imagine(
        self,
        world_model: WorldModel,
        h_start: torch.Tensor,
        s_start: torch.Tensor,
        H: int = 15,
    ):
        """
        Rollout in the learned world model.

        Args:
            world_model: The pretrained WorldModel used to dream into the future
            h_start: (B, hidden_size)
            s_start: (B, latent_dim)
            H: horizon of rollout
        """

        rssm = world_model.rssm
        # reward = world_model.reward
        h_t, s_t = h_start, s_start
        B = h_start.size(0)

        outputs = []
        for _ in range(H):
            a_t = self.actor(h_t, s_t)
            # Making sure to pass embed=None for open loop rollout, no observations
            s_next, h_next, _, _, _, _ = rssm.step(s_t, h_t, a_t, embed=None)
            outputs.append({"a": a_t, "s": s_next, "h": h_next})
            h_t = h_next
            s_t = s_next

        res = {}
        for key in outputs[0].keys():
            res[key] = torch.stack([x[key] for x in outputs], dim=1)

        h_dreamed = res["h"].view(-1, rssm.hidden_size)  # (horizon*B, hidden_size)
        s_dreamed = res["s"].view(-1, rssm.latent_dim)  # (horizon*B, latent_dim)
        a_dreamed = res["a"].view(H, B, -1)

        return h_dreamed, s_dreamed, a_dreamed
