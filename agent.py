import torch
import torch.nn as nn

class Actor(nn.Module):
    """
    
    "The action model outputs a tanh mean scaled by a factor of 5 and a softplus
    standard deviation for the Normal distribution that is then transformed
    using tanh" - Dreamer, Appendix A, Model components

    Policy network: q_phi(a_t | s_t)
    
    """
    def __init__(self, action_dim: int=3, latent_dim: int=30, hidden_dim: int=300):
        super().__init__()

        input_dim = latent_dim + hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ReLU()  # nn.ELU()  # 
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_std = nn.Linear(hidden_dim, action_dim)
        self.tanh = nn.Tanh()
        self.softp = nn.Softplus()

    def reparam(self, mu, sigma):
        """
        The action model outputs a tanh mean scaled by a factor of 5 and a softplus standard deviation for the Normal distribution that is then transformed using tanh.
        """
        
        z = mu + sigma * torch.randn_like(mu)  # randn_like uses same device as mu
        z = self.tanh(z)
        return z
        

    def forward(self, h, s):
        """

        Value network: v_Psi(s_t)
        
        See Dreamer eq. 3
        a_tau = tanh(mu_phi(s_tau) + sigma_phi(s_tau) epsilon), epsilon ~ Normal(0, I)

        Args:
            h: Deterministic state h_t
            s: Stochastic state s_t
        Returns:
            
        """
        
        x = torch.cat([h, s], dim=1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))

        # "The action model outputs a tanh mean scaled by a factor of 5..."
        mu = self.actor_mean(x)
        mu = 5 * self.tanh(mu)
        # "...and a softplus standard deviation for the Normal distribution that is then transformed using tanh"
        sigma = self.actor_std(x)
        sigma = self.softp(sigma)

        z = self.reparam(mu, sigma)

        return z


class Critic(nn.Module):
    def __init__(self, input_dim: int=230, latent_dim: int=30, hidden_dim: int=300):
        super().__init__()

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