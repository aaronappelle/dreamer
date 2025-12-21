import torch
import torch.nn as nn


class DynamicsLoss(nn.Module):
    """
    Implements the RSSM loss from PlaNet:
    PlaNet, Section 3 RSSM, "Training Objective", equation (3)
    """

    def __init__(self):
        super().__init__()
        self.bceloss = nn.BCEWithLogitsLoss()

    def recon_obs(self, o, o_recon):
        return torch.mean((o - o_recon).pow(2))

    def recon_rew(self, r, r_pred):
        return torch.mean((r - r_pred).pow(2))

    def discount(self, d, d_pred):
        return self.bceloss(d_pred, d)

    def KL(self, prior_mu, prior_logvar, post_mu, post_logvar):
        """
        Ref: https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence#Multivariate_normal_distributions

        Analytical solution to compute KL divergence between two multivariate
        Gaussian distributions (prior and posterior). Uses "free nats" clipping
        from PlaNet to avoid over-regularization.

        Args:
            prior_mu: Mean of prior distribution, shape (B, T, latent_dim)
            prior_logvar: Log variance of prior distribution, shape (B, T, latent_dim)
            post_mu: Mean of posterior distribution, shape (B, T, latent_dim)
            post_logvar: Log variance of posterior distribution, shape (B, T, latent_dim)

        Returns:
            kl: Scalar KL divergence loss, clipped to minimum of 3 nats
        """

        prior_var = torch.exp(prior_logvar)
        post_var = torch.exp(post_logvar)

        div = 0.5 * (
            prior_logvar
            - post_logvar
            + ((post_var + (post_mu - prior_mu).pow(2)) / prior_var)
            - 1.0
        )

        div = torch.sum(div, dim=-1)

        # "Free Nats"
        # See PlaNet, Appendix A:
        # "We do not scale the KL divergence terms relatively to the
        # reconstruction terms but grant the model 3 free nats by clipping the
        # divergence loss below this value"
        # Basically, clip the KL to not punish small deviations
        # 1 nat = the amount of information gained when observing an event of probability 1/e (~0.3679)
        # IMPORTANT: torch.max masks the flow of gradient (deriv = 0), so setting a min KL here makes the loss ignore this term
        div_clip = torch.max(div, torch.tensor(3.0, device=div.device))
        kl = torch.mean(div_clip)

        return kl

    def forward(
        self,
        o,
        o_recon,
        r,
        r_pred,
        d,
        d_pred,
        prior_mu,
        prior_logvar,
        post_mu,
        post_logvar,
    ):

        loss = (
            self.recon_obs(o, o_recon)
            + self.recon_rew(r, r_pred)
            + self.KL(prior_mu, prior_logvar, post_mu, post_logvar)
            + self.discount(d, d_pred)
        )

        return loss


def lambda_return(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap: torch.Tensor,
    gamma: torch.Tensor = None,
    lam: float = 0.95,
):
    """
    Implements Dreamer eq. (6)
    Section 3, "Value Estimation"

    Computes the lambda-return, using the simplified recursive form
    V_lambda(s_tau) = r_tau + gamma(1-lambda) v(s_{tau+1}) + gamma*lambda V_lambda(s_{tau+1})

    See Reference, e.g.,
    https://ai.stackexchange.com/questions/11783/how-can-the-lambda-return-be-defined-recursively
    for derivation from the form given in the Dreamer paper, which does not flatten
    the recursion and would result in an O(H^2) implementation instead of O(H)

    Original theory from Sutton 1988: https://link.springer.com/article/10.1007/bf00115009

    Appendix A, Hyper Parameters:
    "We compute the V_lambda targets with gamma = 0.99 and lambda = 0.95."

    Args:
        rewards: (H, B, 1) sequence of predicted rewards r_tau: [r_1, r_2, ..., r_H]
        values: (H, B, 1) sequence of predicted values v_psi(s_tau): [v_1, v_2, ..., v_H]
        bootstrap: (B, 1) value of state after the horizon v_{H+1}
            initializes V_lambda(s_H) ~= v(s_H)
        gamma: (H, B, 1) tensor of discount factors for each step (if None, defaults to 0.99 for all steps)
        lam: (float) weighting parameter
    """
    if gamma is None:
        # use default gamma of 0.99
        gamma = torch.ones_like(rewards) * 0.99
    H = rewards.size(0)
    # V_lambda(s_{tau+1})
    V_lambda_next = bootstrap
    # append bootstrap values (B, 1) to values (H, B)
    # bootstrap.unsuqeeze(0) -> (1, B)
    values = torch.concat((values, bootstrap.unsqueeze(0)), dim=0)
    res = []
    for tau in range(H - 1, -1, -1):
        # Get r_tau
        r_tau = rewards[tau]
        # Get the discount
        d_tau = gamma[tau]
        # Get v(s_{tau+1}):
        v_next = values[tau + 1]
        # V_lambda(s_tau)
        V_lam_s_t = r_tau + d_tau * (1 - lam) * v_next + d_tau * lam * V_lambda_next
        # save result
        res.append(V_lam_s_t)
        V_lambda_next = V_lam_s_t

    return torch.stack(res[::-1], dim=0)


class ActorLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, V_lam, weights):
        """
        Implements Dreamer eq. (7)
        Section 3, "Learning objective"

        Args:
            V_lam: torch.Tensor, (H, B)
            weights: torch.Tensor, (H, B)
        """
        # V_lam = lambda_return(rewards, values, bootstrap)
        # return -V_lam.mean()
        return -torch.mean(V_lam * weights)


class CriticLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, values, V_lam, weights):
        """
        Implements Dreamer eq. (8)
        Section 3, "Learning objective"
        """
        # V_lam = lambda_return(rewards, values, bootstrap)

        # IMPORTANT:
        # "The value model is updated to regress the targets, around which we stop
        # the gradient as typical"
        # use .detach() on the targets to prevent the Critic from changing its
        # predictions to move V_lam closer to v_phi(s_tau) rather than improving
        # accuracy, as it should

        #  return 0.5 * torch.mean((values - V_lam.detach()).pow(2))
        mse = (values - V_lam.detach()).pow(2)
        return 0.5 * torch.mean(mse * weights)
