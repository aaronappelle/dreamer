import torch
import torch.nn as nn


class DynamicsLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def recon_obs(self, o, o_recon):
        return torch.mean((o - o_recon).pow(2))

    def recon_rew(self, r, r_pred):
        return torch.mean((r - r_pred).pow(2))
    
    def KL(self, prior_mu, prior_logvar, post_mu, post_logvar):
        """
        Ref: https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence#Multivariate_normal_distributions

        Analytical solution to compute KL between two multivariate gaussian dists
        Here we have prior and posterior

        """

        prior_var = torch.exp(prior_logvar)
        post_var = torch.exp(post_logvar)

        div = 0.5 * (prior_logvar - post_logvar + (
            (post_var + (post_mu - prior_mu).pow(2)) / prior_var) - 1.0)
        
        div = torch.sum(div, dim=-1)

        # "Free Nats"
        # See PlaNet, Appendix A:
        # "We do not scale the KL divergence terms relatively to the
        # reconstruction terms but grant the model 3 free nats by clipping the
        # divergence loss below this value"
        # Basically, clip the KL to not punish small deviations
        div_clip = torch.max(div, torch.tensor(3.0, device=div.device))
        kl = torch.mean(div_clip)

        return kl

    def forward(self, o, o_recon, r, r_pred, prior_mu, prior_logvar, post_mu, post_logvar):
        
        loss = (self.recon_obs(o, o_recon) +
            self.recon_rew(r, r_pred) +
            self.KL(prior_mu, prior_logvar, post_mu, post_logvar))
        
        return loss