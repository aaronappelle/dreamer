# Initialize dataset with S random seed episodes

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