import argparse
import os
import pickle
import random

import imageio
import numpy as np
import torch
from tqdm import tqdm

from agent import Critic, DreamerAgent
from buffer import Buffer
from loss import ActorLoss, CriticLoss, DynamicsLoss, lambda_return
from world_model import WorldModel


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exp_name",
        type=str,
        default="default",
        help="Experiment name for organizing save directories",
    )
    parser.add_argument(
        "--env_name",
        type=str,
        default="Hopper-v5",
        help="Name of Gymnasium environment to use"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=10, help="Number training epochs")
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=100,
        help="Number of batch samples per epoch",
    )
    parser.add_argument(
        "--buffer_len", type=int, default=1000, help="Number of frames in replay buffer"
    )
    parser.add_argument(
        "--n_buffer_ep",
        type=int,
        default=5,
        help="Number of episodes to simulate in replay buffer",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False, help="Enable verbose output"
    )
    parser.add_argument(
        "--explore_vis_freq",
        type=int,
        default=10,
        help="Frequency (epochs) for exploration visualization GIF",
    )

    return parser.parse_args()


def set_seed(SEED):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    # For cuDNN reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # For hash seeds
    os.environ["PYTHONHASHSEED"] = str(SEED)


def sanity_check(
    model: WorldModel, buffer: Buffer, device: str, epoch: int, save_dir="figures"
):
    """
    Runs a visual sanity check of the world model:
    1. Feeds 50 steps of data to the model (posterior).
    2. Predicts the next 10 steps open-loop (prior).
    3. Generates a side-by-side GIF of Ground Truth vs Reconstruction.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Assume 50 steps for context and 10 steps for open-loop prediction
    obs, acts, rews, _ = buffer.sample(batch_size=1, seq_length=60)

    # obs: (B, T, H, W, C) = (1, 60, 64, 64, 3)
    obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0
    acts_tensor = torch.tensor(acts, dtype=torch.float32).to(device)

    # (B, T, H, W, C) -> (B, T, C, H, W) for the encoder
    obs_input = obs_tensor.permute(0, 1, 4, 2, 3)

    B, T, C, H, W = obs_input.shape
    context_len = 50

    with torch.no_grad():
        # Encode images for posterior step
        embeds = model.encoder(obs_input.reshape(-1, C, H, W))
        embeds = embeds.view(B, T, -1)

        # Do the Rollout
        h = torch.zeros(B, model.rssm.hidden_size).to(device)
        s = torch.zeros(B, model.rssm.latent_dim).to(device)
        a = torch.zeros(B, acts_tensor.shape[-1]).to(device)
        recon_states_h = []
        recon_states_s = []
        for t in range(T):
            # Input embedding
            if t < context_len:
                # Use real image embedding (Posterior)
                emb = embeds[:, t]
            else:
                # Use None (Prior -- Open Loop)
                emb = None

            s, h, _, _, _, _ = model.rssm.step(s, h, a, embed=emb)

            recon_states_h.append(h)
            recon_states_s.append(s)

            # Update action for next step
            a = acts_tensor[:, t]

        # Decode to visualize reconstruction
        recon_states_h = torch.stack(recon_states_h, dim=1)  # (B, T, hidden)
        recon_states_s = torch.stack(recon_states_s, dim=1)  # (B, T, latent)

        flat_h = recon_states_h.view(B * T, -1)
        flat_s = recon_states_s.view(B * T, -1)

        recon_imgs = model.decoder(flat_h, flat_s)
        recon_imgs = recon_imgs.reshape(B, T, 3, 64, 64)

        # Back to (B, T, H, W, C) for visualization
        recon_imgs = recon_imgs.permute(0, 1, 3, 4, 2)
        # Clip values to [0,1] for proper image scaling
        recon_imgs = torch.clip(recon_imgs, 0, 1)

    # Convert to 8-bit images
    gt_np = (obs_tensor[0].cpu().numpy() * 255).astype(np.uint8)
    recon_np = (recon_imgs[0].cpu().numpy() * 255).astype(np.uint8)
    frames = []
    for t in range(T):
        gt_frame = gt_np[t]
        recon_frame = recon_np[t]
        # Annotate the open loop mode part
        if t >= context_len:
            # Red border: [255, 0, 0]
            border_width = 2
            recon_frame[:border_width, :] = [255, 0, 0]
            recon_frame[-border_width:, :] = [255, 0, 0]
            recon_frame[:, :border_width] = [255, 0, 0]
            recon_frame[:, -border_width:] = [255, 0, 0]
        # Concatenate side by side (Ground Truth | Reconstruction)
        frame = np.concatenate([gt_frame, recon_frame], axis=1)
        frames.append(frame)

    # Save GIF
    save_path = os.path.join(save_dir, f"vis_epoch_{epoch}.gif")
    imageio.mimsave(save_path, frames, fps=10)
    print(f"Saved visualization to {save_path}")


def main(args):
    """
    command:

    python main.py --exp_name my_experiment --verbose
    """
    seed = args.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create experiment directory structure
    exp_dir = os.path.join("experiments", args.exp_name)
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    figures_dir = os.path.join(exp_dir, "figures")
    explore_dir = os.path.join(figures_dir, "exploration")
    world_model_dir = os.path.join(figures_dir, "world_model")

    for d in [exp_dir, checkpoint_dir, figures_dir, explore_dir, world_model_dir]:
        os.makedirs(d, exist_ok=True)

    if args.verbose:
        print(f"Experiment directory: {exp_dir}")
        print(f"Using seed {args.seed}")
        print(f"Using device: {device}")

    # Initialize dataset with S random seed episodes
    if args.verbose:
        print(f"Creating Replay Buffer...")
    buffer = Buffer(seed=seed, n_frames=args.buffer_len, env_name=args.env_name)
    buffer.create_dataset(args.n_buffer_ep, verbose=args.verbose)
    # save the dataset...
    dataset = buffer.episodes
    dataset_path = os.path.join(exp_dir, "dataset.pkl")
    with open(dataset_path, "wb") as f:
        pickle.dump(dataset, f)
    # with open("dataset.pkl", "rb") as f:
    #     buffer.episodes = pickle.load(f)

    # Initialize models
    world_model = WorldModel(action_dim=buffer.action_dim).to(device)
    dreamer_agent = DreamerAgent(action_dim=buffer.action_dim).to(device)
    # "We draw batches of 50 sequences of length 50 to train the world model, value
    # model, and action model models using Adam (Kingma and Ba, 2014) with learning
    # rates 6×10−4, 8×10−5, 8×10−5, respectively and scale down gradient norms that
    # exceed 100."
    opt_wm = torch.optim.Adam(world_model.parameters(), lr=6e-4)
    opt_actor = torch.optim.Adam(dreamer_agent.actor.parameters(), lr=8e-5)
    opt_critic = torch.optim.Adam(dreamer_agent.critic.parameters(), lr=8e-5)

    horizon = 15
    batch_size = 50

    crit_dyn = DynamicsLoss()
    crit_act = ActorLoss()
    crit_critic = CriticLoss()
    ##### Loop until convergence #####
    for epoch in range(args.epochs):

        epoch_loss_theta = 0.0
        epoch_loss_phi = 0.0
        epoch_loss_psi = 0.0
        ##### Loop update steps C=1..C #####
        for step in tqdm(range(args.steps_per_epoch), desc=f"Epoch {epoch} steps"):

            ##### Dynamics learning #####
            ## Draw B data sequences {(a_t, o_t, r_t)}_{t=k}^{k+L} from the dataset
            # default batch size, seq_length = 50, 50
            obs, acts, rews, discounts = buffer.sample(batch_size=batch_size)

            obs = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0
            acts = torch.tensor(acts, dtype=torch.float32).to(device)
            rews = (
                torch.tensor(rews, dtype=torch.float32).unsqueeze(-1).to(device)
            )  # (B, T, 1)
            discounts = torch.tensor(discounts, dtype=torch.float32).to(device)

            ## Compute model states s_t ~ p_theta(s_t | s_{t-1}, a_{t-1}, o_t)
            # forward pass through world model
            recon, res = world_model(obs, acts)

            ## Permute target obs to match recon shape (B, T, C, H, W) for loss calculation
            # obs is (B, T, H, W, C) -> target needs to be (B, T, C, H, W)
            target = obs.permute(0, 1, 4, 2, 3)

            # loss
            theta_loss = crit_dyn(
                target,
                recon,
                rews,
                res["r"],
                discounts,
                res["d"],
                res["prior_mu"],
                res["prior_logvar"],
                res["post_mu"],
                res["post_logvar"],
            )

            ## Update theta (world model params) using representation learning
            opt_wm.zero_grad()
            theta_loss.backward()
            # Dreamer: "scale down gradient norms that exceed 100"
            torch.nn.utils.clip_grad_norm_(world_model.parameters(), max_norm=100.0)
            opt_wm.step()
            epoch_loss_theta += theta_loss.item()

            ##### Behavior learning #####
            ## Imagine trajectories {(s_t, a_t)}_{t=t}^{t+H} from the dataset
            # Important: detach tensor so grads don't flow back from
            # Agent thru World Model in this step
            h_start = res["h"].detach().view(-1, world_model.rssm.hidden_size)
            s_start = res["s"].detach().view(-1, world_model.rssm.latent_dim)
            h_dreamed, s_dreamed, a_dreamed = dreamer_agent.imagine(
                world_model=world_model, h_start=h_start, s_start=s_start, H=horizon
            )

            ## Predict rewards E[q_theta(r_t | s_t)] and values v_psi(s_t)
            r_dreamed = world_model.reward(h_dreamed, s_dreamed).view(
                horizon, -1, 1
            )  # (horizon, B*T=2500, 1)
            v_dreamed = dreamer_agent.critic(h_dreamed, s_dreamed).view(
                horizon, -1, 1
            )  # (horizon, B*T=2500, 1)

            # Predict discounts
            d_dreamed = world_model.discount(h_dreamed, s_dreamed).view(horizon, -1, 1)
            # network outputs raw logits...
            gamma = torch.sigmoid(d_dreamed)  # (H, B*T=2500, 1)

            ## Compute value estimates V_lambda(s_t)
            # v_dreamed: (H, B*T, 1) -> bootstrap (B*T=2500, 1)
            bootstrap = v_dreamed[-1, :].clone()
            r_dreamed = r_dreamed[:-1]
            v_dreamed = v_dreamed[:-1]
            gamma = gamma[:-1]
            V_lam = lambda_return(r_dreamed, v_dreamed, bootstrap, gamma)

            # weights = cumulative product of discounts:
            # product of being alive at step $k$ is the product of survival probs
            # of all previous steps
            # add 1.0 for the first step instead of 0.99 (agent is certainly alive at start)
            weights = torch.cat([torch.ones_like(gamma[:1]), gamma[:-1]], dim=0)
            # IMPORTANT: use .detach to stop gradient, as we don't want the agent to learn to "make the episode end" to reduce the loss magnitude
            weights = torch.cumprod(weights, dim=0).detach()  # also (H,B)

            ## Update phi (action model params) using action learning
            phi_loss = crit_act(V_lam, weights)
            opt_actor.zero_grad()
            phi_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                dreamer_agent.actor.parameters(), max_norm=100.0
            )
            opt_actor.step()
            epoch_loss_phi += phi_loss.item()

            ## Update psi (critic model params) using value learning
            # IMPORTANT: Gradient isolation:
            # detach posterior states (h_start, s_start) so Agent loss doesn't update World Model.
            # Recompute v_dreamed with detached imagination states for Critic loss so critic
            # learns to evaluate states, not change them (no gradients to Actor).
            # (avoids stale graph error after actor weights are updated)
            h_start, s_start = h_dreamed.detach(), s_dreamed.detach()
            v_dreamed = dreamer_agent.critic(h_start, s_start).view(
                horizon, -1, 1
            )  # (horizon, B*T=2500, 1)
            v_dreamed = v_dreamed[:-1]
            psi_loss = crit_critic(v_dreamed, V_lam, weights)
            opt_critic.zero_grad()
            psi_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                dreamer_agent.critic.parameters(), max_norm=100.0
            )
            opt_critic.step()
            epoch_loss_psi += psi_loss.item()

        avg_loss_theta = epoch_loss_theta / args.steps_per_epoch
        avg_loss_phi = epoch_loss_phi / args.steps_per_epoch
        avg_loss_psi = epoch_loss_psi / args.steps_per_epoch
        print(
            f"Epoch {epoch} Avg Loss: Theta {avg_loss_theta:.4f}, Phi {avg_loss_phi:.4f}, Psi {avg_loss_psi:.4f}"
        )

        torch.save(world_model.state_dict(), os.path.join(checkpoint_dir, f"world_epoch_{epoch}.pth"))
        torch.save(dreamer_agent.state_dict(), os.path.join(checkpoint_dir, f"agent_epoch_{epoch}.pth"))

        ##### Environment interaction #####
        new_ep = buffer.create_exploration(
            agent=dreamer_agent,
            world_model=world_model,
            device=device,
            verbose=args.verbose,
        )
        # NOTE: seed is handled/incremented by buffer
        ## Add experience to dataset
        buffer.episodes.append(new_ep)

        # Save exploration visualization every N epochs
        if args.explore_vis_freq > 0 and epoch % args.explore_vis_freq == 0:
            explore_path = os.path.join(explore_dir, f"explore_epoch_{epoch}.gif")
            new_ep.to_gif(explore_path)
            print(f"Saved exploration visualization to {explore_path}")

            sanity_check(world_model, buffer, device, epoch, save_dir=world_model_dir)
            print(f"Saved world_model sanity check to {world_model_dir}")

    print("DONE")


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    main(args)
