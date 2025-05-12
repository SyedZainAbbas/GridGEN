import os
import torch
from torch_geometric.data import Data
import pypsa
import json
import pandas as pd
from utils import create_logger

# Set up logging
logger = create_logger("prepare_data", "logs/prepare_data.log")
logger.info("Starting data preparation...")

def create_edge_attributes(network):
    bus_mappings = {bus: idx for idx, bus in enumerate(network.buses.index)}
    def add_reverse_directions(df):
        reverse_df_map = {"bus0": "bus1", "bus1": "bus0", "p0": "p1", "p1": "p0", "q0": "q1", "q1": "q0"}
        reverse_df = df.rename(columns=reverse_df_map)
        reverse_df = reverse_df[df.columns]
        combined_df = pd.concat([df, reverse_df], axis=0)
        return combined_df.sort_values(by=["bus0", "bus1"]).reset_index(drop=True)
    
    def get_line_data():
        p0 = network.lines_t["p0"].loc["now"]
        p1 = network.lines_t["p1"].loc["now"]
        q0 = network.lines_t["q0"].loc["now"]
        q1 = network.lines_t["q1"].loc["now"]
        line_dynamic_data = pd.DataFrame(
            {"p0": p0, "p1": p1, "q0": q0, "q1": q1}
            )
        line_static_data = network.lines[["bus0", "bus1", "x_pu_eff", "r_pu_eff", "s_nom"]]
        line_data = line_static_data.join(line_dynamic_data)
        line_data["bus0"] = line_data["bus0"].map(bus_mappings)
        line_data["bus1"] = line_data["bus1"].map(bus_mappings)
        return line_data
    
    def get_trafo_data():
        p0 = network.transformers_t["p0"].loc["now"]
        p1 = network.transformers_t["p1"].loc["now"]
        q0 = network.transformers_t["q0"].loc["now"]
        q1 = network.transformers_t["q1"].loc["now"]
        trafo_dynamic_data = pd.DataFrame(
            {"p0": p0, "p1": p1, "q0": q0, "q1": q1}
            )
        trafo_static_data = network.transformers[["bus0", "bus1", "x_pu_eff", "r_pu_eff", "s_nom"]]
        trafo_data = trafo_static_data.join(trafo_dynamic_data)
        trafo_data["bus0"] = trafo_data["bus0"].map(bus_mappings)
        trafo_data["bus1"] = trafo_data["bus1"].map(bus_mappings)
        return trafo_data
    
    line_data = get_line_data()
    trafo_data = get_trafo_data()
    edge_attributes = pd.concat([line_data, trafo_data], axis=0)
    edge_attributes = edge_attributes.reset_index(drop=True)
    edge_attributes = add_reverse_directions(edge_attributes)
    edge_index = edge_attributes[['bus0', 'bus1']].values.T
    return edge_attributes

def create_node_attributes(network):
    bus_mappings = {bus: idx for idx, bus in enumerate(network.buses.index)}
    v_mag_pu = network.buses_t["v_mag_pu"].loc["now"]
    v_ang = network.buses_t["v_ang"].loc["now"]
    p = network.buses_t["p"].loc["now"]
    q = network.buses_t["q"].loc["now"]
    node_features = pd.DataFrame([v_mag_pu, v_ang, p, q]).T
    node_features.columns = ["v_mag_pu", "v_mag_pu", "p", "q"]
    slack = node_features.index[network.buses.control == "Slack"]
    node_features["is_slack"] = node_features.index.isin(slack)
    node_features["is_slack"] = node_features["is_slack"].map({True: 1., False: 0.})
    node_features["v_nom"] = network.buses.v_nom
    node_features = node_features.reset_index()
    node_features["Bus"] = node_features["Bus"].map(bus_mappings)
    node_features = node_features.set_index("Bus")
    return node_features

def make_pyg_data(node_features, edge_attributes):
    """
    Creates a PyG Data object from node and edge attributes.
    """
    # convert to tensors
    x = torch.tensor(node_features.values, dtype=torch.float)
    edge_index = torch.tensor(edge_attributes[["bus0", "bus1"]].values.T, dtype=torch.long)
    edge_attributes = torch.tensor(edge_attributes.drop(columns=["bus0", "bus1"]).values, dtype=torch.float)
    # create PyG data object
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attributes)

def save_pyg_data(pyg_data, grid):
    save_dir = os.path.join(os.getcwd(), "pyg_data", grid)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(pyg_data, os.path.join(save_dir, "data.pt"))

if __name__ == "__main__":
    print(os.path.abspath(os.curdir))
    # path = os.path.join(os.getcwd(), "grids")
    # print(path)
    grids_added = []
    erroneous_grids = []
    not_converged_grids = []
    grid_dirs = [grid for grid in os.listdir("grids_data_v03")]
    for grid in grid_dirs:
        grid_path = os.path.join("grids_data_v03", grid, "topology/")
        # print(grid_path)
        network = pypsa.Network(grid_path)
        logger.info(network)
        try:
            power_flow = network.pf()
            if power_flow["converged"].loc["now"].loc["0"]:
                edge_attributes= create_edge_attributes(network)
                node_features = create_node_attributes(network)
                pyg_data = make_pyg_data(node_features, edge_attributes)
                print(pyg_data)
                logger.info(f"Saving pyg data for grid: {grid}")
                save_pyg_data(pyg_data, grid)
                grids_added.append(grid)
            else:
                logger.info(f"Power flow did not converge for grid: {grid}")
                not_converged_grids.append(grid)
        except RuntimeError as e:
            logger.error(f"Runtime error: {e}")
            logger.info(f"Graph could not be created for grid: {grid}")
            erroneous_grids.append(grid)
    save_lists = {"not_converged_grids": not_converged_grids, "erroneous_grids": erroneous_grids, "grids_added": grids_added}
    # Save the lists to a JSON file
    with open("save_lists.json", "w") as f:
        json.dump(save_lists, f)
    logger.info(f"Number of grids successfully converted to pyg data: {len(grids_added)}")
    logger.info(f"Number of erroneous grids: {len(erroneous_grids)}")
    logger.info(f"Nmber of grids not converged: {len(not_converged_grids)}")
    logger.info("Data preparation completed.")
