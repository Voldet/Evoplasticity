# Evoplasticity

https://github.com/user-attachments/assets/b20e7d8c-152a-4374-a786-bbcb908a6bef

Evolutionary discovery of synaptic plasticity rules in a biologically grounded GLIF3 mouse visual cortical network.

- **Rediscovery:** recover Oja, STDP, and reward-modulated STDP (R-STDP) rules from synthetic neural activity.
- **Discovery:** search for plasticity rules for grating and natural-image visual change detection (VCD), and IBL continual decision-making.

After cloning, run the configuration and experiment commands from the repository root.

## Install the environment

Use Python 3.13. GPU runs require Linux, an NVIDIA GPU, and an NVIDIA driver compatible with the CUDA 12 JAX packages. See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for driver and platform requirements.

### Using uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then create the environment from the committed lockfile:

```bash
git clone https://github.com/Voldet/Evoplasticity.git
cd Evoplasticity
uv python install 3.13
uv sync --frozen --python 3.13
source .venv/bin/activate
```


### Using pip

Alternatively, with Python 3.13 and Git already installed, run the following from the cloned repository:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins JAX and Flax and selects the required EvoX and BMTK Git branches/revisions. Use the uv installation above for the full set of locked dependency versions.


## Download data and configure paths

The biologically grounded mouse V1 network (GLIF network), LGN parameters, and stimulus files referenced in [paths.json](paths.json) can be downloaded from the [Dropbox GLIF Network folder](https://www.dropbox.com/scl/fo/9d33eedau0iavt7afwzgn/AKfScCUJc70T1-ReFKTZuME/old_version/GLIF%20Network?rlkey=gsz56gzw37lq29mf7faxtn7b1&st=vax725k8&dl=0).
Download and extract the files, then edit `paths.json` to match their locations.

The default configuration uses this layout under `data/GLIF_network/`:

| Configuration key | File | Purpose |
| --- | --- | --- |
| `files.network` | `network_dat.pkl` | V1 neuron parameters and recurrent synapses |
| `files.nodes` | `network/v1_nodes.h5` | Neuron identities and positions |
| `files.node_types` | `network/v1_node_types.csv` | Cell-type metadata |
| `files.lgn_input` | `input_dat.pkl` | Fixed LGN-to-V1 projection |
| `files.lgn_csv` | `lgn_full_col_cells_3.csv` | LGN filter parameters |
| `files.natural_images` | `vcdni_img_10class.h5` | Natural-image stimuli |
| `files.vcd_rates` | `garrett_firing_rates.pkl` | Experimental VCD reference firing rates |
| `files.ibl_rates` | `ibl_rl_firing_rate.pkl` | Experimental IBL reference firing rates |

Path resolution follows these rules:

- `data_dir`, `lgn_cache`, and the `lgn_demo_*`/`lgn_reference_activity` paths are relative to the directory containing the JSON file.
- Entries under `files` are relative to `data_dir`.
- Explicit command-line path overrides are relative to the working directory.
- `--paths-config another/paths.json` selects another configuration file.


### Reference firing rates for cognitive tasks

Reference firing rates can be computed by accessing the corresponding experimental datasets:

- **VCD:** [Allen Brain Observatory Visual Behavior Neuropixels](https://allensdk.readthedocs.io/en/latest/visual_behavior_neuropixels.html).
  The AllenSDK documentation provides data-access and spike-analysis tutorials.
- **IBL continual decision-making:** [IBL Brain-Wide Map](https://docs.internationalbrainlab.org/notebooks_external/2025_data_release_brainwidemap.html).
  Its documentation provides access to spike recordings and behavioral data.

Compute one firing rate per selected recorded neuron using the population and observation window appropriate for your analysis. Save the resulting rates as a nonempty, finite, nonnegative one-dimensional NumPy array in a pickle file.
Use `files.vcd_rates` for the VCD reference and `files.ibl_rates` for the IBL reference, updating the filenames in `paths.json` if necessary.

**The loader expects spikes per millisecond and multiplies the stored values by 1,000 to obtain Hz.** If you compute rates in Hz, divide them by 1,000 before saving. Dataset access and firing-rate preprocessing are separate from the rule-search commands below.

## Run rediscovery

The workflow has two stages: generate synthetic ground truth and search for a rule. The following example runs all three benchmarks with 9,000 neurons, 3,000 candidates, and 100 generations:

```bash
for rule in oja stdp rstdp; do
  python -m rediscovery.generate \
    --paths-config paths.json \
    --rule "$rule" \
    --output "data/rediscovery/$rule" \
    --neurons 9000 \
    --trials 1000 \
    --steps 2000 \
    --train-steps 1000

  python -m rediscovery.train \
    --data "data/rediscovery/$rule" \
    --output "results/rediscovery/$rule" \
    --population 3000 \
    --generations 100 \
    --candidate-batch-size 32
done
```


## Run behavioral discovery

The available task selections are:

| `--task` | Task |
| --- | --- |
| `vcd` | Joint grating and natural-image VCD; objectives are averaged across both sessions |
| `grating` | Grating VCD only |
| `naturalimage` | Natural-image VCD only |
| `ibl` | IBL continual decision-making |

### Visual change detection

```bash
python -m discovery.train \
  --paths-config paths.json \
  --task vcd \
  --output results/discovery/vcd \
  --neurons 9000 \
  --types 289 \
  --population 3000 \
  --generations 300 \
  --train-steps 300 \
  --validation-steps 300 \
  --candidate-batch-size 32

python -m discovery.evaluate \
  --search results/discovery/vcd \
  --paths-config paths.json \
  --training-trials 300 \
  --test-trials 300 \
  --sessions 5 \
  --candidate-batch-size 1
```

For separate searches, use `--task grating` or `--task naturalimage` and choose a different output directory for each. For VCD, `--train-steps` and `--validation-steps` count trials; each trial lasts 180 ms.

- `--sessions`: The number of independent, repeated evaluations (default: 1). In each session, the process starts from the initial network, trains using the selected rule, and then tests the model with frozen weights. Since the random stimulus sequences differ across sessions, the final score is the average of these results. In the joint VCD setting, grating stimuli and natural images are evaluated separately in each session.

- `--candidate-batch-size`: The number of candidate rules processed simultaneously per batch on each GPU. For example, setting this to 32 during training means that each GPU processes 32 candidate rules per batch; this parameter is independent of the number of trials.

### IBL continual decision-making

```bash
python -m discovery.train \
  --paths-config paths.json \
  --task ibl \
  --output results/discovery/ibl \
  --neurons 9000 \
  --types 289 \
  --population 3000 \
  --generations 300 \
  --train-steps 300 \
  --validation-steps 300 \
  --optimal-actions 5 \
  --candidate-batch-size 32

python -m discovery.evaluate \
  --search results/discovery/ibl \
  --paths-config paths.json \
  --training-trials 300 \
  --test-trials 300 \
  --sessions 5 \
  --candidate-batch-size 1
```

For IBL, training and validation lengths are action-step budgets. Each action step lasts 50 ms, and the default optimal action count is 5. The evaluation options `--training-trials` and `--test-trials` also specify action-step budgets for this task.

The search directory contains `population.npz`, `summary.json`, and `network.pkl`. Evaluation selects the candidate with the lowest task loss on the Pareto front, runs new sessions with a training prefix and frozen test period, and writes `final_test.json`.
