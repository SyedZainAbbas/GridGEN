import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, List, Union, Tuple, Dict, Any
from torch_geometric.nn import GCNConv

def create_logger(name: str, log_file: str, log_level: str = "INFO") -> logging.Logger:
    """
    Create a logger that writes to both console and a file.
    
    Args:
        name (str): Name of the file.
        log_file (str): Path to the log file.
        log_level (str, optional): Logging level. Defaults to "INFO".
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    # Create a custom logger
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")


    # Create handlers
    c_handler = logging.StreamHandler()
    f_handler = logging.FileHandler(log_file)
    
    # Add formatter to handlers
    c_handler.setFormatter(formatter)
    f_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(c_handler)
    logger.addHandler(f_handler)

    logger.propagate = False

    return logger

def get_initial_edges(num_nodes: int, device: torch.device, initial_edge_density: float = 1.0) -> torch.Tensor:
    """
    Create initial sparse edge structure for graph initialization.
    
    Args:
        num_nodes (int): Number of nodes in the graph.
        device (torch.device): Device to place the tensor on.
        initial_edge_density (float, optional): Sparsity factor controlling edge density. Defaults to 1.0.
        
    Returns:
        torch.Tensor: Edge index tensor of shape [2, num_edges].
    """
    mask = torch.rand(num_nodes, num_nodes, device=device) < initial_edge_density
    mask = torch.tril(mask, -1)  # Lower triangular to avoid self-loops
    mask = mask + mask.t()  # Make symmetric
    edge_index = mask.nonzero(as_tuple=False).t().contiguous()
    return edge_index

class Encoder(nn.Module):
    """
    Graph Convolutional Network (GCN) encoder for Variational Graph Autoencoder.

    Args:
        input_features (int): Number of input node features.
        hidden_dim (int): Dimension of hidden layer.
        latent_dim (int): Dimension of latent space.
        dropout (float, optional): Dropout probability. Defaults to 0.3.
    """

    def __init__(self, input_features: int, hidden_dim: int, latent_dim: int, dropout: float=0.3):
        super().__init__()
        self.conv1 = GCNConv(input_features, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.conv_mu = GCNConv(hidden_dim, latent_dim)
        self.conv_logvar = GCNConv(hidden_dim, latent_dim)
        self.dropout = dropout

    def forward(self, x: Tensor, edge_index: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Forward pass through the encoder.
        
        Args:
            x (torch.Tensor): Node feature matrix of shape [num_nodes, input_features].
            edge_index (torch.Tensor): Graph connectivity in COO format of shape [2, num_edges].
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Mean and log variance of latent distribution.
        """
        x = F.relu(self.ln1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        mu = self.conv_mu(x, edge_index)
        logvar = self.conv_logvar(x, edge_index)
        return mu, logvar

class MLPDecoder(nn.Module):
    """
    MLP-based decoder for graph generation.
    
    Args:
        latent_dim (int): Dimension of input latent vectors.
        hidden_dim (List[int]): List of hidden layer dimensions.
        dropout (float, optional): Dropout probability. Defaults to 0.3.
        **kwargs: Additional arguments.
    """
    def __init__(self, latent_dim: int, hidden_dim: List[int], dropout: float=0.3, **kwargs: Any):
        super().__init__()
        self.dropout = dropout
        
        # Create MLP layers
        layers = []
        input_dim = 2 * latent_dim
        
        for i in range(len(hidden_dim)):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_dim[i]))
            else:
                layers.append(nn.Linear(hidden_dim[i-1], hidden_dim[i]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.dropout))
            
        # Final layer for edge prediction
        layers.append(nn.Linear(hidden_dim[-1], 1))
        layers.append(nn.Sigmoid())
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, z: Tensor, edge_index: Optional[Tensor] = None, sigmoid: bool = True) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Forward pass through the MLP decoder.
        
        Args:
            z (Tensor): Node embeddings [num_nodes, latent_dim].
            edge_index (Tensor, optional): Edge indices [2, num_edges].
                If None, computes probabilities for all possible edges.
            sigmoid (bool, optional): Whether to apply sigmoid to output. Defaults to True.
                
        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]:
                - In training mode: Edge probabilities [num_edges, 1].
                - In inference mode: (edge_index, edge_probabilities) tuple.
        """
        num_nodes = z.size(0)
        device = z.device
        
        if edge_index is None:
            # For generation/inference: start with initial random sparse edges
            edge_index = get_initial_edges(num_nodes, device)
        
        # Get node embeddings for the edges
        z_i = z[edge_index[0]]  # Source node embeddings [num_edges, latent_dim]
        z_j = z[edge_index[1]]  # Target node embeddings [num_edges, latent_dim]
        z_concat = torch.cat([z_i, z_j], dim=-1)  # [num_edges, 2*latent_dim]
        
        # Compute edge probabilities
        edge_probs = self.mlp(z_concat)
        
        if self.training:
            return edge_probs.squeeze()
        else:
            return edge_index, edge_probs.squeeze()
    

class GCNDecoderBase(nn.Module):
    """Base class for GCN-based graph decoders.
    
    Args:
        latent_dim (int): Dimension of input latent vectors.
        hidden_dim (List[int]): List of hidden dimensions for GCN layers.
        dropout (float, optional): Dropout probability. Defaults to 0.3.
    """
    def __init__(self, latent_dim: int, hidden_dim: List[int], dropout: float = 0.3):
        super().__init__()
        
        # Initial projection from latent space
        self.projection = nn.Linear(latent_dim, hidden_dim[0])
        self.ln_proj = nn.LayerNorm(hidden_dim[0])
        
        # GCN layers for message passing
        self.convs = nn.ModuleList()
        self.lns = nn.ModuleList()
        
        for i in range(len(hidden_dim)-1):
            self.convs.append(GCNConv(hidden_dim[i], hidden_dim[i+1]))
            self.lns.append(nn.LayerNorm(hidden_dim[i+1]))
            
        # Edge prediction
        self.edge_predictor = nn.Linear(2*hidden_dim[-1], 1)
        self.dropout = dropout


class StandardGCN(GCNDecoderBase):
    """Standard GCN decoder with single forward pass.
    
    Args:
        latent_dim (int): Dimension of input latent vectors.
        hidden_dim (List[int]): List of hidden dimensions for GCN layers.
        dropout (float, optional): Dropout probability. Defaults to 0.3.
    """
    def __init__(self, latent_dim: int, hidden_dim:List[int], dropout: float=0.3):
        super().__init__(latent_dim, hidden_dim, dropout)
    
    def forward(self, z: Tensor, edge_index: Optional[Tensor] = None, sigmoid: bool = True) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Forward pass through the StandardGCN decoder.
        
        Args:
            z (Tensor): Node embeddings [num_nodes, latent_dim].
            edge_index (Tensor, optional): Edge indices [2, num_edges].
                If None, computes probabilities for all possible edges.
            sigmoid (bool, optional): Whether to apply sigmoid to output. Defaults to True.
                
        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]:
                - In training mode: Edge probabilities [num_edges, 1].
                - In inference mode: (edge_index, edge_probabilities) tuple.
        """
        num_nodes = z.size(0)
        device = z.device
        
        # Initial feature transformation
        h = F.relu(self.ln_proj(self.projection(z)))
        h = F.dropout(h, p=self.dropout, training=self.training)

        # Handle different phases consistently
        if edge_index is None:
            # For generation: start with initial random edges
            edge_index = get_initial_edges(num_nodes, device)

        # Message passing with current edges
        for i, conv in enumerate(self.convs):
            h = F.relu(self.lns[i](conv(h, edge_index)))
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Predict edge probabilities
        h_i, h_j = h[edge_index[0]], h[edge_index[1]]
        edge_probs = torch.sigmoid(self.edge_predictor(torch.cat([h_i, h_j], dim=-1)))

        if self.training:
            return edge_probs.squeeze()
        else:
            return edge_index, edge_probs.squeeze()

class IterativeGCN(GCNDecoderBase):
    """Iterative GCN decoder that refines edge predictions over multiple iterations.
    
    Args:
        latent_dim: Dimension of input latent vectors
        hidden_dim: List of hidden dimensions for GCN layers
        dropout: Dropout probability
        iterations: Number of edge refinement iterations
        initial_edge_density: Initial density of random edges (as fraction of total possible edges)
        edge_retention_ratio: Fraction of edges to keep after each iteration
        exploration_edge_density: Density of random exploration edges added each iteration
    """
    def __init__(self, latent_dim: int, hidden_dim: List[int], dropout: float = 0.3, 
                 iterations: int = 3, initial_edge_density: float = 0.125, 
                 edge_retention_ratio: float = 0.04, exploration_edge_density: float = 0.01):
        super().__init__(latent_dim, hidden_dim, dropout)
        self.iterations = iterations
        self.initial_edge_density = initial_edge_density
        self.edge_retention_ratio = edge_retention_ratio
        self.exploration_edge_density = exploration_edge_density
    
    def forward(self, z: Tensor, edge_index: Optional[Tensor] = None, sigmoid: bool = True) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Forward pass through the IterativeGCN decoder.
        
        Args:
            z (Tensor): Node embeddings [num_nodes, latent_dim].
            edge_index (Tensor, optional): Edge indices [2, num_edges].
                If None, computes probabilities for all possible edges.
            sigmoid (bool, optional): Whether to apply sigmoid to output. Defaults to True.
                
        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]:
                - In training mode: Edge probabilities [num_edges, 1].
                - In inference mode: (edge_index, edge_probabilities) tuple.
        """
        num_nodes = z.size(0)
        device = z.device
        
        # Project latent vectors to initial node features
        h = F.relu(self.ln_proj(self.projection(z)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Handle different phases consistently
        if edge_index is None:
            # For generation: start with initial random sparse edges
            edge_index = get_initial_edges(num_nodes, device, initial_edge_density=self.initial_edge_density)
        
        # Message passing with current edges
        for i, conv in enumerate(self.convs):
            h = F.relu(self.lns[i](conv(h, edge_index)))
            h = F.dropout(h, p=self.dropout, training=self.training)

        # Iterative refinement loop
        edge_preds = []
        for _ in range(self.iterations):     
            # Predict edge probabilities
            h_i, h_j = h[edge_index[0]], h[edge_index[1]]
            edge_probs = torch.sigmoid(self.edge_predictor(torch.cat([h_i, h_j], dim=-1)))
            edge_preds.append(edge_probs)
            
            if self.training:
                # During training, just use the known edges
                continue
            else:
                # During generation, update edges based on predictions
                if _ < self.iterations - 1:
                    # Sample new edges based on current predictions
                    top_edges = torch.topk(edge_probs.squeeze(), k=int(self.edge_retention_ratio*num_nodes*num_nodes))
                    new_edges = edge_index[:, top_edges.indices]
                    
                    # Add some random edges for exploration
                    random_edges = get_initial_edges(num_nodes, device, initial_edge_density=self.exploration_edge_density)
                    edge_index = torch.cat([new_edges, random_edges], dim=1)
                    # Remove duplicates
                    edge_index = torch.unique(edge_index, dim=1)
                    
        if self.training:
            return edge_preds[-1].squeeze()
        else:
            return edge_index, edge_preds[-1].squeeze()
