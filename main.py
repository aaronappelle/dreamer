from buffer import Buffer
import numpy as np
from loss import DynamicsLoss
from models import WorldModel
import torch
import random
import os
import argparse
import imageio
import pickle
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--epochs', type=int, default=5, help='Number training epochs')
    parser.add_argument('--steps_per_epoch', type=int, default=500, help='Number of batch samples per epoch')
    parser.add_argument('--buffer_len', type=int, default=200, help='Number of frames in replay buffer') # TODO: put back to 1000
    parser.add_argument('--n_buffer_ep', type=int, default=5, help='Number of episodes to simulate in replay buffer')
    parser.add_argument('--verbose', action='store_true', default=False, help='Enable verbose output')

    return parser.parse_args()

def seed(SEED):
    # For Python random module
    random.seed(SEED)
    # For Numpy
    np.random.seed(SEED)
    # For Torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    # For cuDNN reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # For hash-based sources of nondeterminism
    os.environ['PYTHONHASHSEED'] = str(SEED)

def sanity_check(model, buffer, device, epoch, save_dir='checkpoints'):
    """
    Runs a visual sanity check:
    1. Feeds 50 steps of data to the model (posterior).
    2. Predicts the next 10 steps open-loop (prior).
    3. Generates a side-by-side GIF of Ground Truth vs Reconstruction.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Sample a sequence (batch_size=1, seq_length=60)
    # We need 50 steps for context and 10 steps for open-loop prediction
    obs, acts, rews, _ = buffer.sample(batch_size=1, seq_length=60)

    # Prepare tensors
    # obs: (B, T, H, W, C) -> (1, 60, 64, 64, 3)
    obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0
    acts_tensor = torch.tensor(acts, dtype=torch.float32).to(device)

    # We need (B, T, C, H, W) for the encoder
    obs_input = obs_tensor.permute(0, 1, 4, 2, 3)

    B, T, C, H, W = obs_input.shape
    context_len = 50

    with torch.no_grad():
        # 1. Encode images
        embeds = model.encoder(obs_input.reshape(-1, C, H, W))
        embeds = embeds.view(B, T, -1)

        # 2. Rollout
        h = torch.zeros(B, model.rssm.hidden_size).to(device)
        s = torch.zeros(B, model.rssm.latent_dim).to(device)
        a = torch.zeros(B, acts_tensor.shape[-1]).to(device)

        recon_states_h = []
        recon_states_s = []

        for t in range(T):
            # Input embedding:
            # If t < context_len: Use real image embedding (Posterior)
            # If t >= context_len: Use None (Prior / Open Loop)
            emb = embeds[:, t] if t < context_len else None

            s, h, _, _, _, _ = model.rssm.step(s, h, a, embed=emb)
            
            recon_states_h.append(h)
            recon_states_s.append(s)

            # Update action for next step
            a = acts_tensor[:, t]

        # 3. Decode
        recon_states_h = torch.stack(recon_states_h, dim=1) # (B, T, hidden)
        recon_states_s = torch.stack(recon_states_s, dim=1) # (B, T, latent)

        flat_h = recon_states_h.view(B*T, -1)
        flat_s = recon_states_s.view(B*T, -1)

        recon_imgs = model.decoder(flat_h, flat_s)
        recon_imgs = recon_imgs.reshape(B, T, 3, 64, 64)

        # Back to (B, T, H, W, C) for visualization
        recon_imgs = recon_imgs.permute(0, 1, 3, 4, 2)
        recon_imgs = torch.clamp(recon_imgs, 0, 1)

    # Convert to numpy uint8
    gt_np = (obs_tensor[0].cpu().numpy() * 255).astype(np.uint8)
    recon_np = (recon_imgs[0].cpu().numpy() * 255).astype(np.uint8)

    frames = []
    for t in range(T):
        gt_frame = gt_np[t]
        recon_frame = recon_np[t]

        # Add red border to reconstruction if in open loop mode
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
    save_path = os.path.join(save_dir, f'sanity_epoch_{epoch}.gif')
    imageio.mimsave(save_path, frames, fps=10)
    print(f'Saved visual sanity check to {save_path}')

def main(args):
    """
    command:

    python main.py --verbose
    """
    seed = args.seed
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.verbose:
        print(f'Using seed {args.seed}')
        print(f'Using device: {device}')


    # Initialize dataset with S random seed episodes
    if args.verbose:
        print(f'Creating Replay Buffer...')
    buffer = Buffer(seed=seed, n_frames=args.buffer_len)
    # buffer.create_dataset(args.n_buffer_ep, verbose=args.verbose)
    # # save the dataset for now...
    # dataset = buffer.episodes
    # # INSERT_YOUR_CODE
    # with open("dataset.pkl", "wb") as f:
    #     pickle.dump(dataset, f)
    with open("dataset.pkl", "rb") as f:
        buffer.episodes = pickle.load(f)


    # Initialize model
    model = WorldModel().to(device)
    # "We draw batches of 50 sequences of length 50 to train the world model, value
    # model, and action model models using Adam (Kingma and Ba, 2014) with learning
    # rates 6×10−4, 8×10−5, 8×10−5, respectively and scale down gradient norms that
    # exceed 100."
    optimizer = torch.optim.Adam(model.parameters(), lr=6e-4) #1e-3

    criterion = DynamicsLoss()

    for epoch in range(args.epochs):
        
        epoch_loss = 0.0

        for step in tqdm(range(args.steps_per_epoch), desc=f"Epoch {epoch} steps"):
            # default batch size, seq_length = 50, 50
            obs, acts, rews, _ = buffer.sample()

            obs = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0
            acts = torch.tensor(acts, dtype=torch.float32).to(device)
            rews = torch.tensor(rews, dtype=torch.float32).unsqueeze(-1).to(device) # (B, T, 1)
                

            # forward pass through world model
            recon, r_pred, res = model(obs, acts)
            
            # Permute target obs to match recon shape (B, T, C, H, W) for loss calculation
            # obs is (B, T, H, W, C) -> target needs to be (B, T, C, H, W)
            target = obs.permute(0, 1, 4, 2, 3)

            # loss
            loss = criterion(target, recon, rews, r_pred, 
                                res['prior_mu'], res['prior_logvar'],
                                res['post_mu'], res['post_logvar'])

            optimizer.zero_grad()
            loss.backward()

            # Dreamer: "scale down gradient norms that exceed 100"
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()

        avg_loss = epoch_loss / args.steps_per_epoch
        print(f"Epoch {epoch}: Average Loss {avg_loss:.4f}")

        # Run visual sanity check once per epoch
        sanity_check(model, buffer, device, epoch)

        torch.save(model.state_dict(), f"world_model_epochs_{epoch}.pth")

    print('DONE')

    # Initialize neural network parameters (theta, phi, psi) randomly

    ##### Loop until convergence #####

        ##### Loop update steps C=1..C #####

            ##### Dynamics learning #####

            # Draw B data sequences {(a_t, o_t, r_t)}_{t=k}^{k+L} from the dataset

            # Compute model states s_t ~ p_theta(s_t | s_{t-1}, a_{t-1}, o_t)

            # Update theta using representation learning

            ##### Behavior learning #####

            # Imagine trajectories {(s_t, a_t)}_{t=t}^{t+H} from the dataset

            # Predict rewards E[q_theta(r_t | s_t)] and values v_psi(s_t)

            # Compute value estimates V_lambda(s_t)

            # Update phi using action learning

            # Update psi using value learning

        ##### Environment interaction #####
        
        # Reset environment

        ##### Loop time steps T=1..T #####

            # Compute model states s_t ~ p_theta(s_t | s_{t-1}, a_{t-1}, o_t)

            # Compute action a_t ~ q_phi(a_t | s_t)

            # Add exploration noise to action

            # Execute action and observe reward r_t and next observation o_{t+1}

        # Add experience to dataset

if __name__ == "__main__":
    args = parse_args()
    seed(args.seed)
    main(args)