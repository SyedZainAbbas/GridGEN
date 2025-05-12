
import json
from typing import Dict, Tuple, Optional, Union, Any, List

import torch
from torch import Tensor
from torch_geometric.nn import VGAE
from torch_geometric.data import Data

from utils import create_logger, Encoder, MLPDecoder, StandardGCN, IterativeGCN, get_initial_edges

with open("config.json", "r") as file:
    configs = json.load(file)

DATA = configs["data"]
DECODER = configs["decoders"][str(configs["decoder"])]
BATCH_SIZE = configs["batch_size"]
LEARNING_RATE = configs["learning_rate"]
EPOCHS = configs["epochs"]
LATENT_DIM = configs["latent_dim"]
GCN_HIDDEN_DIM = configs["gcn_hidden_dim"]
MLP_HIDDEN_DIM = configs["mlp_hidden_dim"]
ENCODER_HIDDEN_DIM = configs["encoder_hidden_dim"]
DROPOUT = configs["dropout"]
BETA = configs["beta"]
MLP_LAYERS = configs["mlp_layers"]
ITERATIONS = configs["iterations"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Set up logger
logger = create_logger(
    name="test_model",
    log_file="logs/test_model.log"
)

def generate_graph(
    model: VGAE, 
    num_nodes: int, 
    threshold: float = 0.5, 
    symmetric: bool = True, 
    remove_self_loops: bool = True
) -> Tuple[Tensor, Tensor]:
    """
    Generate a synthetic graph using the trained model.
    
    Args:
        model: Trained VGAE model
        num_nodes: Number of nodes in generated graph
        threshold: Probability threshold for edge inclusion (0-1)
        symmetric: Force symmetric adjacency (undirected graph)
        remove_self_loops: Whether to remove self-connections
        
    Returns:
        Tuple containing:
            - adj_matrix: Dense adjacency matrix [num_nodes, num_nodes]
            - edge_index: Sparse edge connections [2, num_edges]
    """
    model.eval()
    with torch.no_grad():
        # 1. Sample latent embeddings
        z = torch.randn(num_nodes, LATENT_DIM).to(DEVICE)
        
        # 2. Generate probabilistic adjacency
        if model.decoder._get_name() == "InnerProductDecoder":
            edge_index = get_initial_edges(
                num_nodes,device=DEVICE, initial_edge_density=1.0)
            edge_probs = model.decoder(z, edge_index).squeeze()
        else:
            edge_index, edge_probs = model.decoder(z)        
        adj_matrix = torch.zeros((num_nodes, num_nodes), device=DEVICE)
        adj_matrix[edge_index[0], edge_index[1]] = edge_probs.squeeze()

        # 3. Threshold to get binary adjacency
        adj_matrix = (adj_matrix > threshold).float()
        
        # 4. Post-processing
        if symmetric:
            adj_matrix = torch.tril(adj_matrix) + torch.tril(adj_matrix, -1).t()
            
        if remove_self_loops:
            adj_matrix.fill_diagonal_(0)
        
        # 5. Convert to edge_index format
        edge_index = adj_matrix.nonzero(as_tuple=False).t().contiguous()
        
        return adj_matrix.cpu(), edge_index.cpu()
    

def load_model(
    model_path: str, 
    initial_edge_density: float, 
    edge_retention_ratio: float, 
    exploration_edge_density: float
) -> VGAE:
    """
    Load the model state from a file.
    
    Args:
        model_path: Path to the saved model state
        initial_edge_density: Initial density of edges for iterative GCN
        edge_retention_ratio: Ratio of edges to retain between iterations for iterative GCN
        exploration_edge_density: Density of exploration edges for iterative GCN
        
    Returns:
        Loaded VGAE model
        
    Raises:
        ValueError: If the data type or decoder type is not recognized
        RuntimeError: If loading the model state fails
    """
    if DATA.lower() == "dingo":
        ENCODER_INPUT_FEATURES = 6 
    elif DATA.lower() == "graphpf":
        ENCODER_INPUT_FEATURES = 7
    else:
        raise ValueError(f"Data is not correctly set in configs. The data takes only 'dingo' and 'graphpf' as values.")
    encoder = Encoder(
        input_features=ENCODER_INPUT_FEATURES, hidden_dim=ENCODER_HIDDEN_DIM, 
        latent_dim=LATENT_DIM, dropout=DROPOUT
    )
    if DECODER.upper() == "DEFAULT":
        decoder = None
    elif DECODER.upper() == "MLP":
        decoder = MLPDecoder(
            latent_dim=LATENT_DIM, hidden_dim=MLP_HIDDEN_DIM, 
            num_layers=MLP_LAYERS, dropout=DROPOUT
        )
    elif DECODER.upper() == "GCN":
        decoder = StandardGCN(
            latent_dim=LATENT_DIM, hidden_dim=GCN_HIDDEN_DIM, 
            dropout=DROPOUT
        )
    elif DECODER.upper() == "ITERATIVE_GCN":
        decoder = IterativeGCN(
            latent_dim=LATENT_DIM, hidden_dim=GCN_HIDDEN_DIM, dropout=DROPOUT,
            iterations=ITERATIONS, initial_edge_density=initial_edge_density,
            edge_retention_ratio= edge_retention_ratio, exploration_edge_density= exploration_edge_density)
    else:   
        raise ValueError(f"Unknown decoder type: {DECODER}")

    model = VGAE(encoder, decoder).to(DEVICE)
    logger.info(f"Loading model from {model_path}")
    try:
        model.load_state_dict(torch.load(model_path)["state_dict"])
        model.to(DEVICE)
        logger.info(f"Successfully loaded model state.\n{model}")
        return model
    except Exception as e:
        logger.error(f"Error loading model state: {e}")
        raise RuntimeError(
            f"""Failed to load model state from {model_path}. Check whether the selected encoder and
            decoder have the same architecture as the saved model."""
        )

if __name__ == "__main__":

    # Example Path: "models/graphpf/iterative_gcn/20250510_195740_5.pt"
    model_path = "models/graphpf/mlp/20250510_195617_5.pt"
    if model_path is None:
        raise ValueError("Model path is not provided. Please provide a valid model path.")
    logger.info(f"Model Path: {model_path}")
    logger.info(f"Using {DATA.lower()} data")
    logger.info(f"Decoder: {DECODER}")
    model = load_model(model_path, 0.09, 0.02, 0.01)
    num_nodes = [100, 200, 300, 400, 500]
    threshold = [0.7,0.75,0.8,0.85]
    for nodes in num_nodes:
        logger.info(f"Num of nodes: {nodes}")
        for thresh in threshold:
            logger.info("Generating graph...")
            logger.info(f"Threshold: {thresh}")
            adj_matrix, edge_index = generate_graph(model, nodes, threshold=thresh)
            logger.info(f"Generated graph: {Data(edge_index=edge_index, num_nodes=nodes)}")
        print("")
