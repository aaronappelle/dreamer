from buffer import Buffer
import numpy as np
from loss import DynamicsLoss
from models import WorldModel
import torch
import random
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--epochs', type=int, default=5, help='Number training epochs')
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
    buffer.create_dataset(args.n_buffer_ep, verbose=args.verbose)

    # Initialize model
    model = WorldModel().to(device)
    # "We draw batches of 50 sequences of length 50 to train the world model, value
    # model, and action model models using Adam (Kingma and Ba, 2014) with learning
    # rates 6×10−4, 8×10−5, 8×10−5, respectively and scale down gradient norms that
    # exceed 100."
    optimizer = torch.optim.Adam(model.parameters(), lr=6e-4)

    criterion = DynamicsLoss()

    for epoch in range(args.epochs):
        
        # default batch size, seq_length = 50, 50
        obs, acts, rews, _ = buffer.sample()

        obs = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0
        acts = torch.tensor(acts, dtype=torch.float32).to(device)
        rews = torch.tensor(rews, dtype=torch.float32).unsqueeze(-1).to(device) # (B, T, 1)
            

        # forward pass through world model
        recon, r_pred, res = model(obs, acts)

        # loss
        loss = criterion(obs, recon, rews, r_pred, 
                            res['prior_mu'], res['prior_logvar'],
                            res['post_mu'], res['post_logvar'])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}: Loss {loss.item()}")

    # torch.save(model.state_dict(), "world_model.pth")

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