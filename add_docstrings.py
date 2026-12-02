"""Run once: adds a docstring to every function and class that lacks one."""
import ast
from pathlib import Path

MODULES = {
    "__init__": "AML graph structuring and smurfing detection engine.",
    "data": "Synthetic wire data with planted laundering patterns.",
    "pipeline": "Runs all five units end to end.",
    "unit1": "Unit I: network model, exceptions, streaming and Pandas chains.",
    "unit2": "Unit II: Patsy features, rare-event logit and ML ensemble.",
    "unit3": "Unit III: vectorised NumPy and a Numba gufunc.",
    "unit4_memmap_njit_viz": "Unit IV: memmap storage, cycle detection, HDF5 and plots.",
    "unit5": "Unit V: PySpark components, autoencoder and FastAI classifier.",
}
DOCS = {
    "createSampleStreams": "Write labelled synthetic wires to one JSONL and one CSV file.",
    "add": "Append one wire record.",
    "when": "Pick a random timestamp.",
    "main": "Run the full pipeline.",
    "CircularFlowDetectedError": "Funds returned to their origin within the time window.",
    "WireTransfer": "One validated, immutable wire transfer.",
    "fromRecord": "Validate a raw record and build a WireTransfer.",
    "EntityResolver": "Union-find that merges accounts sharing an identifier.",
    "__init__": "Set up the object state.",
    "resolve": "Return the representative entity of an account.",
    "link": "Merge the entities of two accounts.",
    "AccountNetwork": "Directed transfer network with online cycle detection.",
    "findPath": "Depth-first search for a time-ordered path to the target.",
    "addTransfer": "Add a wire and raise if it closes a cycle.",
    "toDataframe": "Return all wires, with entity ids, as a DataFrame.",
    "readFile": "Yield valid wires from a file and log bad rows.",
    "streamWireFiles": "Lazily merge time-sorted files into one stream.",
    "detectFanBursts": "Flag fan-in and fan-out bursts in a rolling window.",
    "side": "Compute rolling counts for senders or receivers.",
    "buildFeatures": "Create burst, pass-through and amount features from past data.",
    "timeSplit": "Split chronologically into train and test sets.",
    "metrics": "Return ROC-AUC and PR-AUC.",
    "fitRareEventLogit": "Weighted logistic regression with intercept correction.",
    "fitEnsemble": "Blend GradientBoosting and IsolationForest scores.",
    "adjacencyMatrix": "Build the amount-weighted adjacency matrix.",
    "pairwiseVelocity": "Money per hour flowing between chained wire pairs.",
    "rollingBurstWindows": "Strided windows over each sender's consecutive wires.",
    "blockDiagonalSubgraphs": "Reassemble two communities as a block-diagonal matrix.",
    "pagerankGufunc": "Weighted PageRank centrality.",
    "createWireStore": "Write wires to a structured memmap in chunks.",
    "outOfCoreSubgraph": "Expand a subgraph from seeds, reading one chunk at a time.",
    "cycleKernel": "Iterative depth-first search for time-ordered cycles.",
    "detectCycles": "Return the cycle count and the wire ids involved.",
    "saveHdf5": "Save the subgraph and cycle ids to HDF5.",
    "generatePlots": "Save the jointplot and burst heatmap.",
    "sparkConnectedComponents": "Label connected components by iterative joins.",
    "Autoencoder": "Small autoencoder for anomaly detection.",
    "forward": "Reconstruct the input.",
    "autoencoderErrors": "Train on normal wires and return errors and a threshold.",
    "toTensor": "Standardise values and convert to a tensor.",
    "error": "Mean squared reconstruction error per row.",
    "fastaiClassifier": "Train a FastAI tabular model and score the test set.",
}

for path in Path("src/aml_engine").glob("*.py"):
    lines = path.read_text(encoding="utf-8").splitlines()
    tree = ast.parse("\n".join(lines))
    inserts = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DOCS:
            if ast.get_docstring(node) is None:
                first = node.body[0]
                start = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
                inserts.append((start - 1, " " * first.col_offset + f'"""{DOCS[node.name]}"""'))
    for index, text in sorted(inserts, reverse=True):
        lines.insert(index, text)
    if ast.get_docstring(tree) is None and path.stem in MODULES:
        lines.insert(0, f'"""{MODULES[path.stem]}"""')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"documented {path.name}")