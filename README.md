# Project Use Guide

## 1. Installation
Install the necessary dependencies using pip:

```bash
pip install -r requirements.txt
```

## 2. Data Generation
Generate simulation data using the `data_generation.py` script. The script accepts two arguments:
- `-V`: Number of brain nodes (Currently, only the values 10, 20, 30, and 40 are supported via command-line arguments. To test other node counts, please modify the source code in data_generation.py).
- `-structure`:Topology structure (Currently, only values 1 and 2 are supported via command-line arguments. To explore other topologies, please adjust the implementation in data_generation.py.).

### Output
The script will create a folder named simulation_data in the current directory. The generated data files will be saved in this folder with the naming format `{V}_{structure}_simulation_data.npz`.

### Example

```bash
python data_generation.py -V 10 -structure 1
```

## 3. Running the Metropolis-Hastings
Run `Metropolis-Hastings.py` to obtain estimation results. This script accepts three arguments:
- `-V`:Number of brain nodes. Note: This must match the V value used in the data generation step; otherwise, the program will not run correctly.
- `-K`:Upper limit for the number of clusters.
- `-structure`:Structure ID. This is primarily used for naming the output directories and should match the test data.

### Output
Results are saved in a `{V}_result` directory. Inside, a sub-folder named `{V}_{K}_{structure}_result` will be created containing:
- Execution logs
- Estimated matrix plots
- Trace plots of the Metropolis-Hastings process

### Example

```bash
python Metropolis-Hastings.py -V 10 -K 5 -structure 1
```
