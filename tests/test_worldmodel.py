from loss import DynamicsLoss
from world_model import WorldModel
from world_model import RSSM
import pytest
import torch


@pytest.fixture
def wm():
    return WorldModel()


@pytest.fixture
def rssm():
    return RSSM()


@pytest.fixture
def criterion():
    return DynamicsLoss()


@pytest.fixture
def opt(wm):
    return torch.optim.Adam(wm.parameters(), lr=6e-4)


@pytest.fixture
def dummy_batch():
    B, T = 4, 10
    obs = torch.rand(B, T, 64, 64, 3)
    act = torch.rand(B, T, 3)
    rew = torch.rand(B, T)
    return obs, act, rew


def test_WM_shapes(wm, dummy_batch):

    obs, act, rew = dummy_batch
    recon, r_pred, res = wm.forward(obs, act)
    B, T, H, W, C = obs.size()

    assert recon.size() == (B, T, C, H, W)
    assert r_pred.size() == (B, T)

    assert res["s"].size() == (B, T, 30)
    assert res["h"].size() == (B, T, 200)
    assert res["prior_mu"].size() == (B, T, 30)
    assert res["post_mu"].size() == (B, T, 30)
    assert res["prior_logvar"].size() == (B, T, 30)
    assert res["post_logvar"].size() == (B, T, 30)


def test_wm_gradients(wm, dummy_batch, criterion, opt):
    obs, act, rew = dummy_batch
    recon, r_pred, res = wm(obs, act)
    loss = criterion(
        obs.permute(0, 1, 4, 2, 3),
        recon,
        rew,
        r_pred,
        res["prior_mu"],
        res["prior_logvar"],
        res["post_mu"],
        res["post_logvar"],
    )
    opt.zero_grad()
    loss.backward()

    # Check that gradients exist after backward pass
    # note: model.parameters() returns a generator
    assert next(wm.encoder.parameters()).grad is not None
    assert next(wm.decoder.parameters()).grad is not None
    assert next(wm.rssm.parameters()).grad is not None
    assert next(wm.rssm.post_mu.parameters()).grad is not None
    assert next(wm.rssm.post_logvar.parameters()).grad is not None


def test_rssm_dreaming_mode(wm, dummy_batch):
    obs, act, rew = dummy_batch
    B, T, H, W, C = obs.size()
    h = torch.zeros(B, wm.rssm.hidden_size)
    s = torch.zeros(B, wm.rssm.latent_dim)
    a = torch.zeros(B, act.shape[-1])
    obs_input = obs.permute(0, 1, 4, 2, 3).reshape(-1, C, H, W)
    embeds = wm.encoder(obs_input).view(B, T, -1)
    s_t, h_t, prior_mu, prior_logvar, post_mu, post_logvar = wm.rssm.step(
        s, h, a, embed=None
    )
    assert post_mu is None
    assert post_logvar is None
    for t in range(5):
        emb = embeds[:, t]
        s_t, h_t, prior_mu, prior_logvar, post_mu, post_logvar = wm.rssm.step(
            s, h, a, embed=emb
        )
        assert post_mu is not None
        assert post_logvar is not None


def test_free_nats(dummy_batch, criterion):
    obs, act, rew = dummy_batch
    B, T, H, W, C = obs.size()
    prior_mu = torch.rand(B, 30)
    prior_logvar = torch.rand(B, 30)
    post_mu_sim = torch.clone(prior_mu) + torch.rand(B, 30) * 1e-4  # make very similar
    post_logvar_sim = (
        torch.clone(prior_logvar) + torch.rand(B, 30) * 1e-4
    )  # make very similar

    post_mu_diff = torch.rand(B, 30) * 2  # make very similar
    post_logvar_diff = torch.rand(B, 30) * 2  # make very similar

    kl = torch.sum(
        (
            0.5
            * (
                prior_logvar
                - post_logvar_sim
                + (
                    (torch.exp(post_logvar_sim) + (post_mu_sim - prior_mu).pow(2))
                    / torch.exp(prior_logvar)
                )
                - 1.0
            )
        ),
        dim=-1,
    ).mean()
    loss = criterion.KL(prior_mu, prior_logvar, post_mu_sim, post_logvar_sim)
    assert loss > kl
    assert loss == 3.0

    kl = torch.sum(
        (
            0.5
            * (
                prior_logvar
                - post_logvar_diff
                + (
                    (torch.exp(post_logvar_diff) + (post_mu_diff - prior_mu).pow(2))
                    / torch.exp(prior_logvar)
                )
                - 1.0
            )
        ),
        dim=-1,
    ).mean()
    loss = criterion.KL(prior_mu, prior_logvar, post_mu_diff, post_logvar_diff)
    assert torch.isclose(kl, loss)
